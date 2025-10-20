"""
モデルファイル自動ダウンロードスクリプト

使用方法:
    python download_models.py

モデルファイルのダウンロードリンクを設定してください。
"""

import os
import sys
from pathlib import Path

try:
    import gdown
except ImportError:
    print("❌ gdownがインストールされていません")
    print("   pip install gdown を実行してください")
    sys.exit(1)


# Google Driveの共有リンクをここに設定
# 例: "https://drive.google.com/uc?id=YOUR_FILE_ID"
MODEL_LINKS = {
    # ここにGoogle DriveやDropboxのダウンロードリンクを追加
    # 'improved_efficientnet_b7_fold0.pth': 'YOUR_DOWNLOAD_LINK',
    # 'improved_efficientnet_b7_fold1.pth': 'YOUR_DOWNLOAD_LINK',
    # ...
}

# または、まとめたZIPファイルのリンク
ZIP_LINK = None  # "YOUR_ZIP_DOWNLOAD_LINK"


def create_models_dir():
    """modelsディレクトリを作成"""
    models_dir = Path('models')
    models_dir.mkdir(exist_ok=True)
    return models_dir


def download_file(url, output_path):
    """ファイルをダウンロード"""
    try:
        print(f"📥 ダウンロード中: {output_path.name}")
        gdown.download(url, str(output_path), quiet=False)
        print(f"✅ 完了: {output_path.name}")
        return True
    except Exception as e:
        print(f"❌ エラー: {e}")
        return False


def download_all_models():
    """全モデルファイルをダウンロード"""
    models_dir = create_models_dir()

    if ZIP_LINK:
        # ZIPファイルをダウンロード
        print("📦 ZIPファイルをダウンロード中...")
        zip_path = Path('models.zip')

        if download_file(ZIP_LINK, zip_path):
            # ZIPを解凍
            print("📂 解凍中...")
            import zipfile
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(models_dir)
            zip_path.unlink()
            print("✅ 全モデルファイルのダウンロード完了")
        else:
            print("❌ ダウンロード失敗")
            return False

    elif MODEL_LINKS:
        # 個別にダウンロード
        success_count = 0
        total_count = len(MODEL_LINKS)

        for filename, url in MODEL_LINKS.items():
            output_path = models_dir / filename
            if download_file(url, output_path):
                success_count += 1

        print(f"\n📊 結果: {success_count}/{total_count} ファイルをダウンロード")

        if success_count == total_count:
            print("✅ 全ファイルのダウンロード完了")
            return True
        else:
            print("⚠️  一部ファイルのダウンロードに失敗しました")
            return False

    else:
        print("❌ ダウンロードリンクが設定されていません")
        print("\nこのスクリプトを使用するには:")
        print("1. Google Drive等にモデルファイルをアップロード")
        print("2. 共有リンクを取得")
        print("3. このスクリプトのMODEL_LINKSまたはZIP_LINKを設定")
        print("\nまたは、手動でダウンロードしてmodels/ディレクトリに配置してください")
        return False


def verify_models():
    """モデルファイルの存在を確認"""
    required_models = [
        'improved_efficientnet_b7_fold0.pth',
        'improved_efficientnet_b7_fold1.pth',
        'improved_efficientnet_b7_fold2.pth',
        'improved_efficientnet_b7_fold3.pth',
        'improved_efficientnet_b7_fold4.pth',
        'improved_convnext_large_fold0.pth',
        'improved_convnext_large_fold1.pth',
        'improved_convnext_large_fold2.pth',
        'improved_convnext_large_fold3.pth',
        'improved_convnext_large_fold4.pth',
        'adm_solar_improved_fold0.pth',
        'adm_solar_balanced_fold0.pth',
    ]

    models_dir = Path('models')
    missing = []
    present = []

    for model_name in required_models:
        model_path = models_dir / model_name
        if model_path.exists():
            present.append(model_name)
        else:
            missing.append(model_name)

    print(f"\n📊 モデルファイル確認:")
    print(f"   存在: {len(present)}/{len(required_models)}")

    if missing:
        print(f"\n⚠️  不足しているファイル ({len(missing)}個):")
        for name in missing:
            print(f"   - {name}")
    else:
        print("\n✅ 全モデルファイルが揃っています！")

    return len(missing) == 0


def main():
    print("="*60)
    print("モデルファイル自動ダウンロード")
    print("="*60)

    # 既存ファイルの確認
    if verify_models():
        print("\n既に全モデルファイルが存在します。")
        response = input("再ダウンロードしますか? (y/N): ")
        if response.lower() != 'y':
            return

    # ダウンロード実行
    download_all_models()

    # 最終確認
    print("\n" + "="*60)
    verify_models()
    print("="*60)


if __name__ == '__main__':
    main()
