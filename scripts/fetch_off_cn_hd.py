"""在当前目录创建 off_cn_nutrition_hd。用 OFF 官方批量源获取最多 60 张实拍图。"""
from pathlib import Path

if __package__:
    from .fetch_openfoodfacts_cn import collect
else:
    from fetch_openfoodfacts_cn import collect


def fetch_cn_nutrition_images(max_images=60):
    return collect(Path("off_cn_nutrition_hd"), "", 10, max_images, min_side=450, skip_water=True)


if __name__ == "__main__":
    total = fetch_cn_nutrition_images()
    if total < 60:
        raise SystemExit(f"只取得 {total}/60 张，请检查 candidates.csv")
