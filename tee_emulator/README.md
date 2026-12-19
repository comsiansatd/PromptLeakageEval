# Secure-world prototype on OP-TEE (emulated)

This folder runs part of Our pipeline's secure path inside a real TrustZone trusted execution environment,
OP-TEE 4.4.0, on an emulated Arm board (QEMU 8.2.2 `virt`, two Cortex-A57 cores, TF-A v2.12.0, Linux 6.6).
The secure-world software is real; the hardware is emulated, so **timings are relative, not hardware timings**.

What the trusted application (`ta/secu_ta.c`) does:

1. `CMD_SETKEY` installs a 256-bit AES key. (A deployment would establish it by attestation and key exchange;
   neither is exercised here.)
2. `CMD_LOAD` copies an AES-GCM-encrypted KV cache into secure memory, checks its tag and decrypts it there.
3. `CMD_STEP` decrypts an encrypted query, runs one attention step (dot products, softmax, weighted sum of
   values) over the secure KV cache, and returns the result encrypted under a fresh nonce.
4. `CMD_ALLOCMAX` reports how much heap the TA can allocate.

The normal-world client (`host/main.c`) times each command and runs the same attention step on plaintext in
the normal world for comparison. Every secure output was decrypted afterwards and matched the plaintext
computation to within 2.2e-7 (`results/secu_emulator_results.json`).

## Results (`results/`)

- The default QEMU configuration reserves 15 MiB of secure DRAM for OP-TEE in total; the TA heap was
  set to 12 MiB, of which 11.9 MiB was allocatable.
- KV caches of up to 3.5 MiB (7,168 tokens of one 64-dimensional key and value head in fp32) loaded and decrypted;
  4 MiB failed with `TEE_ERROR_OUT_OF_MEMORY`, because decryption also needs a secure copy of the ciphertext.
  For scale, Qwen2.5-0.5B needs 12 KiB of KV cache per token over all layers, so 3.5 MiB holds about 300 tokens,
  and its weights need 0.23 GiB even at 4 bits.
- Each call into the secure world added 5 to 10 ms in the emulator, roughly constant across cache sizes
  (world switches, parameter copies and AES-GCM on 256 bytes), while the attention itself scaled with the cache.

## Rebuilding

Needs `gcc-aarch64-linux-gnu`, `qemu-system-arm`, `device-tree-compiler`, `python3-pyelftools`,
`python3-cryptography`. The two scripts use the folder `$HOME/optee` of the build machine; change it to your own.
`build1.sh` builds OP-TEE OS, optee_client and busybox and configures Linux;
`build2.sh` builds the kernel (with `init` and the files below as its initramfs) and TF-A. Then, from a folder
holding bl1.bin, bl2.bin, bl31.bin, bl32.bin (tee-header_v2), bl32_extra1.bin (tee-pager_v2),
bl32_extra2.bin (tee-pageable_v2) and bl33.bin (the kernel Image):

    qemu-system-aarch64 -nographic -machine virt,secure=on,virtualization=off -cpu cortex-a57 -smp 2 -m 1536 \
        -bios bl1.bin -semihosting-config enable=on,target=native

Sources: OP-TEE/optee_os and optee_client 4.4.0, ARM-software/arm-trusted-firmware v2.12.0, Linux v6.6,
busybox 1.36.1 (all from GitHub). The initramfs holds busybox, tee-supplicant, libteec, the client
(`/usr/bin/secu_host`), the TA (`/lib/optee_armtz/5ec0b7a1-2c4e-4d8a-9b31-6f2e117ac452.ta`) and the payloads made by
`make_payloads.py`.
