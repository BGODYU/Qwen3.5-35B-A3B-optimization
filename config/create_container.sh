#!/bin/bash
# 创建推理容器（与本次测试完全一致）。
#
# 用法: bash config/create_container.sh
#
# 说明：
#   - 设备全部映射进来，由 HIP_VISIBLE_DEVICES 在起服时挑卡（本项目用 6,7）。
#   - 网络用 host：与他人共享端口，所以端口冲突时要换一个空闲端口。
#   - /data/lipf 挂进去放补丁、脚本与产物（容器里的工作目录）。
set -e

IMAGE=harbor.sourcefind.cn:5443/dcu/admin/base/sglang:0.5.10rc0-ubuntu22.04-dtk26.04-py3.10-20260410
NAME=lipf-qwen35

docker rm -f "$NAME" 2>/dev/null || true

docker run -d --name "$NAME" \
    --network host --ipc host --shm-size 60g \
    --device /dev/kfd --device /dev/dri --device /dev/mkfd --device /dev/shca-ioctl \
    --security-opt seccomp=unconfined \
    -v /opt/hyhal:/opt/hyhal:ro \
    -v /usr/local/hyhal:/usr/local/hyhal:ro \
    -v /data/models:/data/models \
    -v /data/lipf:/data/lipf \
    "$IMAGE" sleep infinity

echo "容器 $NAME 已创建。"
echo "接下来把补丁与脚本放进去（见 README §0.1）："
echo "  docker cp sglang_patched.py $NAME:/data/lipf/qwen35/sglang_patched.py"
echo "  docker cp -r team          $NAME:/data/lipf/qwen35/team"
echo "  docker cp -r moe_cfg_int8  $NAME:/data/lipf/qwen35/moe_cfg_int8"
echo "  docker cp -r scripts       $NAME:/data/lipf/qwen35/scripts"
