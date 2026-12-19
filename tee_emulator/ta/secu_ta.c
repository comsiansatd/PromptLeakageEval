#include <tee_internal_api.h>
#include <tee_internal_api_extensions.h>
#include <string_ext.h>
#include <secu_ta.h>

static TEE_ObjectHandle key_obj = TEE_HANDLE_NULL;
static float *kv;                 /* tokens x 2 x dim: key then value per token */
static uint32_t n_tok, dim;

TEE_Result TA_CreateEntryPoint(void) { return TEE_SUCCESS; }
void TA_DestroyEntryPoint(void) {}
TEE_Result TA_OpenSessionEntryPoint(uint32_t pt, TEE_Param p[4], void **s) { (void)pt; (void)p; (void)s; return TEE_SUCCESS; }
void TA_CloseSessionEntryPoint(void *s) { (void)s; }

static float fexp(float x)          /* exp for x <= 0, enough for a softmax */
{
	float r = 1.0f, t = 1.0f;
	int n = 0, k;
	if (x < -80.0f) return 0.0f;
	while (x < -0.5f) { x += 0.5f; n++; }
	for (k = 1; k < 12; k++) { t *= x / (float)k; r += t; }
	while (n--) r *= 0.60653066f;   /* e^-0.5 */
	return r;
}

static TEE_Result gcm(uint32_t mode, const uint8_t *nonce, uint8_t *tag, const void *in, uint32_t len, void *out)
{
	TEE_OperationHandle op = TEE_HANDLE_NULL;
	TEE_Result res;
	size_t olen = len, tlen = 16;
	if (key_obj == TEE_HANDLE_NULL) return TEE_ERROR_BAD_STATE;
	res = TEE_AllocateOperation(&op, TEE_ALG_AES_GCM, mode, 256);
	if (res) return res;
	res = TEE_SetOperationKey(op, key_obj);
	if (!res) res = TEE_AEInit(op, nonce, 12, 128, 0, 0);
	if (!res) {
		if (mode == TEE_MODE_DECRYPT)
			res = TEE_AEDecryptFinal(op, in, len, out, &olen, tag, 16);
		else
			res = TEE_AEEncryptFinal(op, in, len, out, &olen, tag, &tlen);
	}
	TEE_FreeOperation(op);
	return res;
}

static TEE_Result set_key(uint32_t pt, TEE_Param p[4])
{
	TEE_Attribute a;
	if (pt != TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT, TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE) || p[0].memref.size != 32)
		return TEE_ERROR_BAD_PARAMETERS;
	if (key_obj != TEE_HANDLE_NULL) TEE_FreeTransientObject(key_obj);
	if (TEE_AllocateTransientObject(TEE_TYPE_AES, 256, &key_obj)) return TEE_ERROR_OUT_OF_MEMORY;
	TEE_InitRefAttribute(&a, TEE_ATTR_SECRET_VALUE, p[0].memref.buffer, 32);
	return TEE_PopulateTransientObject(key_obj, &a, 1);
}

static TEE_Result load(uint32_t pt, TEE_Param p[4])
{
	uint8_t *b;
	uint32_t want;
	if (pt != TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT, TEE_PARAM_TYPE_VALUE_INPUT, TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE))
		return TEE_ERROR_BAD_PARAMETERS;
	want = p[1].value.a * 2 * p[1].value.b * sizeof(float);
	if (p[0].memref.size != 28 + want) return TEE_ERROR_BAD_PARAMETERS;
	if (kv) { TEE_Free(kv); kv = NULL; }
	kv = TEE_Malloc(want, TEE_MALLOC_FILL_ZERO);
	if (!kv) return TEE_ERROR_OUT_OF_MEMORY;
	b = p[0].memref.buffer;
	n_tok = p[1].value.a; dim = p[1].value.b;
	/* the ciphertext is copied into secure memory first, so the normal world cannot change it during decryption */
	{
		uint8_t hdr[28];
		void *ct = TEE_Malloc(want, 0);
		TEE_Result r;
		if (!ct) { TEE_Free(kv); kv = NULL; return TEE_ERROR_OUT_OF_MEMORY; }
		TEE_MemMove(hdr, b, 28); TEE_MemMove(ct, b + 28, want);
		r = gcm(TEE_MODE_DECRYPT, hdr, hdr + 12, ct, want, kv);
		TEE_Free(ct);
		if (r) { TEE_Free(kv); kv = NULL; }
		return r;
	}
}

static TEE_Result step(uint32_t pt, TEE_Param p[4])
{
	uint8_t hdr[28], *o;
	float q[512], y[512], *s, mx, z = 0.0f;
	uint32_t i, j;
	TEE_Result r;
	if (pt != TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT, TEE_PARAM_TYPE_MEMREF_OUTPUT, TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE))
		return TEE_ERROR_BAD_PARAMETERS;
	if (!kv || dim > 512 || p[0].memref.size != 28 + dim * 4 || p[1].memref.size < 28 + dim * 4)
		return TEE_ERROR_BAD_STATE;
	{
		uint8_t ct[2048];
		TEE_MemMove(hdr, p[0].memref.buffer, 28);
		TEE_MemMove(ct, (uint8_t *)p[0].memref.buffer + 28, dim * 4);
		r = gcm(TEE_MODE_DECRYPT, hdr, hdr + 12, ct, dim * 4, q);
		if (r) return r;
	}
	s = TEE_Malloc(n_tok * sizeof(float), 0);
	if (!s) return TEE_ERROR_OUT_OF_MEMORY;
	mx = -1e30f;
	for (j = 0; j < n_tok; j++) {
		float a = 0.0f, *k = kv + (size_t)j * 2 * dim;
		for (i = 0; i < dim; i++) a += k[i] * q[i];
		s[j] = a * 0.125f;          /* 1/sqrt(64) */
		if (s[j] > mx) mx = s[j];
	}
	for (j = 0; j < n_tok; j++) { s[j] = fexp(s[j] - mx); z += s[j]; }
	for (i = 0; i < dim; i++) y[i] = 0.0f;
	for (j = 0; j < n_tok; j++) {
		float w = s[j] / z, *v = kv + (size_t)j * 2 * dim + dim;
		for (i = 0; i < dim; i++) y[i] += w * v[i];
	}
	TEE_Free(s);
	TEE_GenerateRandom(hdr, 12);
	{
		uint8_t ct[2048];
		r = gcm(TEE_MODE_ENCRYPT, hdr, hdr + 12, y, dim * 4, ct);
		if (r) return r;
		o = p[1].memref.buffer;
		TEE_MemMove(o, hdr, 28); TEE_MemMove(o + 28, ct, dim * 4);
		p[1].memref.size = 28 + dim * 4;
	}
	return TEE_SUCCESS;
}

static TEE_Result allocmax(uint32_t pt, TEE_Param p[4])
{
	static void *blk[4096];   /* 32 KiB: kept off the 16 KiB TA stack */
	uint32_t n = 0, i;
	if (pt != TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_OUTPUT, TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE))
		return TEE_ERROR_BAD_PARAMETERS;
	while (n < 4096 && (blk[n] = TEE_Malloc(65536, 0)) != NULL) n++;
	for (i = 0; i < n; i++) TEE_Free(blk[i]);
	p[0].value.a = n * 65536;
	return TEE_SUCCESS;
}

TEE_Result TA_InvokeCommandEntryPoint(void *s, uint32_t cmd, uint32_t pt, TEE_Param p[4])
{
	(void)s;
	switch (cmd) {
	case CMD_SETKEY: return set_key(pt, p);
	case CMD_LOAD: return load(pt, p);
	case CMD_STEP: return step(pt, p);
	case CMD_ALLOCMAX: return allocmax(pt, p);
	case CMD_FREE: if (kv) TEE_Free(kv); kv = NULL; n_tok = 0; return TEE_SUCCESS;
	default: return TEE_ERROR_BAD_PARAMETERS;
	}
}
