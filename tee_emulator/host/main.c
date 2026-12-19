/* Our pipeline secure-world prototype, normal-world client: loads AES-GCM encrypted KV caches into the TA,
 * runs attention steps inside the TA and, for comparison, the same plaintext computation in the normal world. */
#include <err.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <tee_client_api.h>
#include <secu_ta.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static void *slurp(const char *f, size_t *n)
{
	FILE *fp = fopen(f, "rb"); void *b; long z;
	if (!fp) return NULL;
	fseek(fp, 0, SEEK_END); z = ftell(fp); fseek(fp, 0, SEEK_SET);
	b = malloc(z); if (fread(b, 1, z, fp) != (size_t)z) errx(1, "read %s", f);
	fclose(fp); *n = z; return b;
}

static void plain_step(const float *kv, const float *q, float *y, uint32_t L, uint32_t d)
{
	float *s = malloc(L * sizeof(float)), mx = -1e30f, z = 0;
	for (uint32_t j = 0; j < L; j++) { float a = 0; for (uint32_t i = 0; i < d; i++) a += kv[(size_t)j*2*d+i]*q[i]; s[j] = a*0.125f; if (s[j] > mx) mx = s[j]; }
	for (uint32_t j = 0; j < L; j++) { s[j] = expf(s[j]-mx); z += s[j]; }
	for (uint32_t i = 0; i < d; i++) y[i] = 0;
	for (uint32_t j = 0; j < L; j++) for (uint32_t i = 0; i < d; i++) y[i] += s[j]/z*kv[(size_t)j*2*d+d+i];
	free(s);
}

int main(int argc, char **argv)
{
	TEEC_Context ctx; TEEC_Session sess; TEEC_Operation op; TEEC_UUID uuid = TA_SECU_UUID;
	uint32_t orig; TEEC_Result r; size_t kn;
	int steps = argc > 1 ? atoi(argv[1]) : 50;
	uint8_t *key = slurp("/root/key.bin", &kn);
	if ((r = TEEC_InitializeContext(NULL, &ctx))) errx(1, "ctx %x", r);
	if ((r = TEEC_OpenSession(&ctx, &sess, &uuid, TEEC_LOGIN_PUBLIC, NULL, NULL, &orig))) errx(1, "open %x/%u", r, orig);
	memset(&op, 0, sizeof(op));
	op.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_OUTPUT, TEEC_NONE, TEEC_NONE, TEEC_NONE);
	r = TEEC_InvokeCommand(&sess, CMD_ALLOCMAX, &op, &orig);
	printf("{\"allocmax_bytes\": %u, \"res\": \"%x\"}\n", op.params[0].value.a, r);
	memset(&op, 0, sizeof(op));
	op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT, TEEC_NONE, TEEC_NONE, TEEC_NONE);
	op.params[0].tmpref.buffer = key; op.params[0].tmpref.size = 32;
	if ((r = TEEC_InvokeCommand(&sess, CMD_SETKEY, &op, &orig))) errx(1, "setkey %x", r);
	const int Ls[] = {64, 128, 256, 512, 1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192};
	for (unsigned li = 0; li < sizeof(Ls)/sizeof(*Ls); li++) {
		char f[64]; size_t n; snprintf(f, sizeof f, "/root/p_%d.bin", Ls[li]);
		uint8_t *b = slurp(f, &n); if (!b) continue;
		uint32_t L = ((uint32_t *)b)[0], d = ((uint32_t *)b)[1];
		size_t kvb = 28 + (size_t)L*2*d*4;
		uint8_t *kvblob = b + 8, *qblob = b + 8 + kvb, out[28 + 2048];
		memset(&op, 0, sizeof(op));
		op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT, TEEC_VALUE_INPUT, TEEC_NONE, TEEC_NONE);
		op.params[0].tmpref.buffer = kvblob; op.params[0].tmpref.size = kvb;
		op.params[1].value.a = L; op.params[1].value.b = d;
		double t0 = now(); r = TEEC_InvokeCommand(&sess, CMD_LOAD, &op, &orig); double tl = now() - t0;
		if (r) { printf("{\"L\": %u, \"dim\": %u, \"kv_bytes\": %zu, \"load\": \"failed %x\"}\n", L, d, kvb - 28, r); free(b); continue; }
		double ts = 0, tmin = 1e9;
		for (int s = 0; s < steps; s++) {
			memset(&op, 0, sizeof(op));
			op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT, TEEC_MEMREF_TEMP_OUTPUT, TEEC_NONE, TEEC_NONE);
			op.params[0].tmpref.buffer = qblob; op.params[0].tmpref.size = 28 + d*4;
			op.params[1].tmpref.buffer = out; op.params[1].tmpref.size = sizeof out;
			t0 = now(); r = TEEC_InvokeCommand(&sess, CMD_STEP, &op, &orig); double dt = now() - t0;
			if (r) errx(1, "step %x", r);
			ts += dt; if (dt < tmin) tmin = dt;
		}
		/* same attention in the normal world on plaintext, for comparison */
		float *pkv = malloc((size_t)L*2*d*4), q[512], y[512];
		FILE *fp; char pf[64]; snprintf(pf, sizeof pf, "/root/plain_%d.bin", Ls[li]);
		fp = fopen(pf, "rb"); if (!fp || fread(pkv, 4, (size_t)L*2*d, fp) != (size_t)L*2*d || fread(q, 4, d, fp) != d) errx(1, "plain");
		fclose(fp);
		double tp = 0, tpmin = 1e9;
		for (int s = 0; s < steps; s++) { t0 = now(); plain_step(pkv, q, y, L, d); double dt = now() - t0; tp += dt; if (dt < tpmin) tpmin = dt; }
		printf("{\"L\": %u, \"dim\": %u, \"kv_bytes\": %zu, \"load_s\": %.6f, \"tee_step_mean_s\": %.6f, \"tee_step_min_s\": %.6f, "
		       "\"plain_step_mean_s\": %.6f, \"plain_step_min_s\": %.6f, \"steps\": %d, \"out_hex\": \"", L, d, kvb - 28, tl, ts/steps, tmin, tp/steps, tpmin, steps);
		for (unsigned i = 0; i < 28 + d*4; i++) printf("%02x", out[i]);
		printf("\", \"plain_y0\": %.6f}\n", y[0]);
		fflush(stdout);
		free(pkv); free(b);
		memset(&op, 0, sizeof(op)); op.paramTypes = TEEC_PARAM_TYPES(TEEC_NONE, TEEC_NONE, TEEC_NONE, TEEC_NONE);
		TEEC_InvokeCommand(&sess, CMD_FREE, &op, &orig);
	}
	TEEC_CloseSession(&sess); TEEC_FinalizeContext(&ctx);
	printf("SECU_DONE\n");
	return 0;
}
