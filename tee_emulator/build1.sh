#!/bin/bash
set -x
cd $HOME/optee
export CROSS_COMPILE=aarch64-linux-gnu-
# OP-TEE OS (secure world), QEMU Armv8-A
make -C optee_os -j2 PLATFORM=vexpress-qemu_armv8a CFG_ARM64_core=y CROSS_COMPILE64=aarch64-linux-gnu- CROSS_COMPILE32=aarch64-linux-gnu- \
  CFG_TEE_CORE_LOG_LEVEL=2 CFG_USER_TA_TARGETS=ta_arm64 O=out/optee > logs/optee_os.log 2>&1; echo optee_os $? >> logs/status
# Linux kernel config (built-ins only)
cd linux && make ARCH=arm64 defconfig > ../logs/kcfg.log 2>&1 && ./scripts/config -d MODULES -e TEE -e OPTEE -e BLK_DEV_INITRD \
  --set-str INITRAMFS_SOURCE $HOME/optee/rootfs -d DEBUG_INFO -e DEBUG_INFO_NONE -d DEBUG_INFO_DWARF_TOOLCHAIN_DEFAULT && make ARCH=arm64 olddefconfig >> ../logs/kcfg.log 2>&1; echo kcfg $? >> ../logs/status
cd ..
# busybox static
cd busybox && make defconfig > ../logs/bb.log 2>&1 && sed -i 's/# CONFIG_STATIC is not set/CONFIG_STATIC=y/; s/CONFIG_TC=y/# CONFIG_TC is not set/' .config && make -j2 CROSS_COMPILE=aarch64-linux-gnu- >> ../logs/bb.log 2>&1; echo busybox $? >> ../logs/status
cd ..
# optee_client (libteec, tee-supplicant)
cd optee_client && make -j2 CROSS_COMPILE=aarch64-linux-gnu- O=../out/client WITH_TEEACL=0 > ../logs/client.log 2>&1; echo client $? >> ../logs/status
cd ..
echo BUILD1_DONE >> logs/status
