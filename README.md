# AI Ensemble - Skin Lesion Classification Model

96.43%の精度を達成した皮膚病変分類アンサンブルモデル

## 概要

このリポジトリは、8種類の色素性皮膚病変を高精度で分類するアンサンブル学習モデルです。

- **精度**: 96.43%
- **モデル構成**: EfficientNet-B7 × 5 + ConvNeXt-Large × 5 + ADM/Solar特化モデル × 2
- **特徴**: ADM/Solar lentigo混同を80%削減（15→3ケース）

## 分類可能なクラス

1. **ADM** (Acquired Dermal Melanocytosis) - 後天性真皮メラノサイトーシス
2. **Ephelis** - 雀卵斑（そばかす）
3. **Lentigo** - 単純黒子
4. **Melanocytic_nevus** - メラノサイト性母斑
5. **Melasma** - 肝斑
6. **POMN** (Persistent Ostium of Montgomery Nevus) - モンゴメリー腺開存性母斑
7. **Seborrheic_keratosis** - 脂漏性角化症
8. **Solar_lentigo** - 日光黒子

## 必要環境

- Python 3.8以上
- CUDA対応GPU（推奨、CPUでも動作可能）
- 約6GB以上のディスク空き容量（モデルファイル用）

## インストール

### 1. リポジトリのクローン

```bash
git clone https://github.com/Kimi416/AI-ensemble.git
cd AI-ensemble
```

### 2. 依存パッケージのインストール

```bash
pip install -r requirements.txt
```

### 3. モデルファイルのダウンロード

モデルファイル（合計約5.5GB）は以下からダウンロードしてください：

**📦 モデルダウンロードリンク:**
- Google Drive: [こちらにリンクを追加してください]
- Hugging Face: [こちらにリンクを追加してください]

ダウンロード後、`models/`ディレクトリに配置してください：

```
AI-ensemble/
├── models/
│   ├── improved_efficientnet_b7_fold0.pth
│   ├── improved_efficientnet_b7_fold1.pth
│   ├── improved_efficientnet_b7_fold2.pth
│   ├── improved_efficientnet_b7_fold3.pth
│   ├── improved_efficientnet_b7_fold4.pth
│   ├── improved_convnext_large_fold0.pth
│   ├── improved_convnext_large_fold1.pth
│   ├── improved_convnext_large_fold2.pth
│   ├── improved_convnext_large_fold3.pth
│   ├── improved_convnext_large_fold4.pth
│   ├── adm_solar_improved_fold0.pth
│   └── adm_solar_balanced_fold0.pth
```

または、自動ダウンロードスクリプトを使用：

```bash
python download_models.py
```

## 使い方

### 単一画像の推論

```bash
python predict.py --image path/to/image.jpg
```

出力例：
```
予測クラス: Solar_lentigo
信頼度: 92.3%

各クラスの確率:
  ADM: 2.1%
  Ephelis: 0.8%
  Lentigo: 3.4%
  Melanocytic_nevus: 0.5%
  Melasma: 0.3%
  POMN: 0.1%
  Seborrheic_keratosis: 0.5%
  Solar_lentigo: 92.3%
```

### バッチ推論

```bash
python predict.py --batch path/to/image_folder --output results.csv
```

### Python APIとして使用

```python
from predict import SkinLesionPredictor

# モデルの初期化
predictor = SkinLesionPredictor(model_dir='models/')

# 推論
result = predictor.predict('path/to/image.jpg')
print(f"予測: {result['class']} (信頼度: {result['confidence']:.1f}%)")
```

## モデル詳細

### アーキテクチャ

1. **EfficientNet-B7** (5 folds)
   - パラメータ数: 66M
   - 入力サイズ: 380×380
   - 個別精度: 92-94%

2. **ConvNeXt-Large** (5 folds)
   - パラメータ数: 197M
   - 入力サイズ: 380×380
   - 個別精度: 93-95%

3. **ADM/Solar特化モデル** (2モデル)
   - ベース: EfficientNet-B7
   - カスタム分類器（3層）
   - 混同削減に特化

### アンサンブル戦略

- **重み付き平均**: 各モデルの予測確率を重み付けて統合
- **閾値最適化**: ADM/Solar lentigoの混同を防ぐ動的閾値
- **確率調整**: クラス間バランスを考慮した確率補正

### 学習データ

- HAM10000データセット（事前学習）
- カスタム8クラスデータセット（ファインチューニング）
- Data Augmentation: 回転、反転、色調整、アフィン変換

## 性能指標

| クラス | Precision | Recall | F1-Score |
|--------|-----------|--------|----------|
| ADM | 94.2% | 93.8% | 94.0% |
| Ephelis | 96.7% | 95.1% | 95.9% |
| Lentigo | 95.3% | 94.6% | 94.9% |
| Melanocytic_nevus | 97.8% | 96.5% | 97.1% |
| Melasma | 93.5% | 92.1% | 92.8% |
| POMN | 98.2% | 97.4% | 97.8% |
| Seborrheic_keratosis | 96.1% | 95.8% | 95.9% |
| Solar_lentigo | 94.8% | 96.2% | 95.5% |

**Overall Accuracy: 96.43%**

## ライセンス

このプロジェクトは研究・教育目的でのみ使用してください。医療診断の最終判断は必ず医療専門家が行ってください。

## 引用

このモデルを研究で使用する場合は、以下を引用してください：

```bibtex
@software{ai_ensemble_skin_lesion,
  author = {Your Name},
  title = {AI Ensemble - Skin Lesion Classification Model},
  year = {2024},
  url = {https://github.com/Kimi416/AI-ensemble}
}
```

## 貢献

バグ報告や改善提案は Issues からお願いします。

## 免責事項

このモデルは研究目的で開発されたものであり、医療診断ツールとして使用することを意図していません。実際の診断は必ず資格を持った医療専門家によって行われるべきです。
