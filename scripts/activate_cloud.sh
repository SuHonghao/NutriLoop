# 在项目根目录运行 source scripts/activate_cloud.sh，仅改变当前终端。
if [ ! -f runtime/cloud310/bin/activate ]; then
    echo '缺少 runtime/cloud310 虚拟环境，请先完成云端准备。' >&2
    return 1
fi
. runtime/cloud310/bin/activate
_nutri_torch_lib="$VIRTUAL_ENV/lib/python3.10/site-packages/torch/lib"
case ":${LD_LIBRARY_PATH:-}:" in
    *":$_nutri_torch_lib:"*) ;;
    *) export LD_LIBRARY_PATH="$_nutri_torch_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
esac
unset _nutri_torch_lib
export YOLO_AUTOINSTALL=false
export YOLO_CONFIG_DIR="$PWD/runtime/ultralytics"
export FLAGS_allocator_strategy=auto_growth
