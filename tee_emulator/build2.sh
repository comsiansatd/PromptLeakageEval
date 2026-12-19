#!/bin/bash
cd $HOME/optee
make -C linux ARCH=arm64 CROSS_COMPILE=aarch64-linux-gnu- -j2 Image > logs/kernel.log 2>&1; echo kernel $? >> logs/status
O=optee_os/out/optee/core
make -C arm-trusted-firmware CROSS_COMPILE=aarch64-linux-gnu- PLAT=qemu SPD=opteed BL32_RAM_LOCATION=tdram \
  ARM_LINUX_KERNEL_AS_BL33=1 BL32=$PWD/$O/tee-header_v2.bin BL32_EXTRA1=$PWD/$O/tee-pager_v2.bin BL32_EXTRA2=$PWD/$O/tee-pageable_v2.bin \
  BL33=$PWD/linux/arch/arm64/boot/Image all fip -j2 > logs/tfa.log 2>&1; echo tfa $? >> logs/status
echo BUILD2_DONE >> logs/status
