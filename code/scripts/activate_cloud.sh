# 在仓库根目录 source scripts/activate_cloud.sh，无须修改系统动态库。
if [ ! -f runtime/cloud310/bin/activate ] || [ -L runtime ] || [ -L runtime/cloud310 ]; then
    echo '请先创建项目内的 runtime/cloud310 虚拟环境。' >&2
    return 1
fi
. runtime/cloud310/bin/activate || return 1
# 与 --prepare 共享私有目录中的 CUDA 库及无版本 cuDNN 别名。
_nutri_libs="$(python -IB - "$VIRTUAL_ENV" <<'PYTHON'
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
from scripts.cloud_bootstrap import gpu_library_path
print(gpu_library_path(sys.argv[1], os.environ.get("LD_LIBRARY_PATH", "")))
PYTHON
)" || return 1
export LD_LIBRARY_PATH="$_nutri_libs"
unset _nutri_libs
export YOLO_AUTOINSTALL=false
export YOLO_CONFIG_DIR="$PWD/runtime/ultralytics"
export FLAGS_allocator_strategy=auto_growth
