# モデルファイル

このディレクトリには、以下の12個のモデルファイル（合計約5.5GB）を配置してください。

## 必要なファイル

### EfficientNet-B7 モデル (5 folds)
- `improved_efficientnet_b7_fold0.pth` (245 MB)
- `improved_efficientnet_b7_fold1.pth` (245 MB)
- `improved_efficientnet_b7_fold2.pth` (245 MB)
- `improved_efficientnet_b7_fold3.pth` (245 MB)
- `improved_efficientnet_b7_fold4.pth` (245 MB)

### ConvNeXt-Large モデル (5 folds)
- `improved_convnext_large_fold0.pth` (749 MB)
- `improved_convnext_large_fold1.pth` (749 MB)
- `improved_convnext_large_fold2.pth` (749 MB)
- `improved_convnext_large_fold3.pth` (749 MB)
- `improved_convnext_large_fold4.pth` (749 MB)

### ADM/Solar 特化モデル
- `adm_solar_improved_fold0.pth` (250 MB)
- `adm_solar_balanced_fold0.pth` (250 MB)

## ダウンロード方法

### オプション 1: 手動ダウンロード

以下のリンクからダウンロードしてこのディレクトリに配置してください：

- **Google Drive**: [ダウンロードリンクをここに追加]
- **Dropbox**: [ダウンロードリンクをここに追加]
- **Hugging Face**: [ダウンロードリンクをここに追加]

### オプション 2: 自動ダウンロード

リポジトリのルートディレクトリで以下のコマンドを実行：

```bash
python download_models.py
```

## 確認方法

全ファイルが揃っているか確認：

```bash
ls -lh models/
```

12個の `.pth` ファイルが表示されればOKです。

## 注意事項

- モデルファイルは `.gitignore` に含まれており、Gitリポジトリには含まれません
- ファイルサイズが大きいため、ダウンロードには時間がかかる場合があります
- 十分なディスク容量（6GB以上）があることを確認してください
