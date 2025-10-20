"""
皮膚病変分類推論スクリプト
96.43%精度アンサンブルモデル
"""

import os
import argparse
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
import timm
from pathlib import Path
import csv


device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


class SkinLesionPredictor:
    """皮膚病変分類予測器"""

    def __init__(self, model_dir='models/'):
        self.model_dir = model_dir
        self.class_names = [
            'ADM',
            'Ephelis',
            'Lentigo',
            'Melanocytic_nevus',
            'Melasma',
            'POMN',
            'Seborrheic_keratosis',
            'Solar_lentigo'
        ]

        self.class_names_jp = {
            'ADM': '後天性真皮メラノサイトーシス',
            'Ephelis': '雀卵斑（そばかす）',
            'Lentigo': '単純黒子',
            'Melanocytic_nevus': 'メラノサイト性母斑',
            'Melasma': '肝斑',
            'POMN': 'モンゴメリー腺開存性母斑',
            'Seborrheic_keratosis': '脂漏性角化症',
            'Solar_lentigo': '日光黒子'
        }

        self.transform = transforms.Compose([
            transforms.Resize((380, 380)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        # モデルの読み込み
        self.models = self._load_models()
        print(f"✅ {len(self.models)}個のモデルを読み込みました")

    def _create_model_b7(self):
        """EfficientNet-B7モデル作成"""
        model = timm.create_model('tf_efficientnet_b7', pretrained=False, num_classes=8)
        return model

    def _create_model_b7_improved(self):
        """改良版EfficientNet-B7モデル作成"""
        model = timm.create_model('tf_efficientnet_b7', pretrained=False, num_classes=8)
        in_features = model.classifier.in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, 8)
        )
        return model

    def _create_model_convnext(self):
        """ConvNeXt-Largeモデル作成"""
        model = timm.create_model('convnext_large', pretrained=False, num_classes=8)
        return model

    def _load_models(self):
        """全モデルの読み込み"""
        models = []

        # 必須モデルファイル
        model_configs = [
            # EfficientNet-B7 (5 folds)
            ('improved_efficientnet_b7_fold0.pth', self._create_model_b7, 1.0),
            ('improved_efficientnet_b7_fold1.pth', self._create_model_b7, 1.0),
            ('improved_efficientnet_b7_fold2.pth', self._create_model_b7, 1.0),
            ('improved_efficientnet_b7_fold3.pth', self._create_model_b7, 1.0),
            ('improved_efficientnet_b7_fold4.pth', self._create_model_b7, 1.0),

            # ConvNeXt-Large (5 folds)
            ('improved_convnext_large_fold0.pth', self._create_model_convnext, 1.2),
            ('improved_convnext_large_fold1.pth', self._create_model_convnext, 1.2),
            ('improved_convnext_large_fold2.pth', self._create_model_convnext, 1.2),
            ('improved_convnext_large_fold3.pth', self._create_model_convnext, 1.2),
            ('improved_convnext_large_fold4.pth', self._create_model_convnext, 1.2),

            # ADM/Solar特化モデル
            ('adm_solar_improved_fold0.pth', self._create_model_b7_improved, 1.5),
            ('adm_solar_balanced_fold0.pth', self._create_model_b7_improved, 1.3),
        ]

        for model_file, create_func, weight in model_configs:
            model_path = os.path.join(self.model_dir, model_file)

            if not os.path.exists(model_path):
                print(f"⚠️  警告: {model_file} が見つかりません")
                continue

            try:
                model = create_func()
                checkpoint = torch.load(model_path, map_location=device, weights_only=False)
                model.load_state_dict(checkpoint['model_state_dict'])
                model.to(device)
                model.eval()
                models.append((model, weight))
            except Exception as e:
                print(f"❌ {model_file} の読み込みに失敗: {e}")

        if len(models) == 0:
            raise RuntimeError("モデルが1つも読み込めませんでした。models/ディレクトリにモデルファイルがあることを確認してください。")

        return models

    def predict(self, image_path, show_probabilities=True):
        """
        画像を分類

        Args:
            image_path: 画像ファイルのパス
            show_probabilities: 各クラスの確率を表示するか

        Returns:
            dict: 予測結果
        """
        # 画像の読み込みと前処理
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0).to(device)

        # アンサンブル予測
        all_probs = []
        weights = []

        with torch.no_grad():
            for model, weight in self.models:
                outputs = model(image_tensor)
                probs = F.softmax(outputs, dim=1)
                all_probs.append(probs)
                weights.append(weight)

        # 重み付き平均
        ensemble_probs = torch.zeros_like(all_probs[0])
        for prob, weight in zip(all_probs, weights):
            ensemble_probs += prob * weight
        ensemble_probs /= sum(weights)

        # ADM/Solar特化調整
        modified_probs = ensemble_probs.clone()
        adm_idx = 0
        solar_idx = 7
        melasma_idx = 4

        modified_probs[:, adm_idx] *= 0.7  # ADM保守的
        modified_probs[:, solar_idx] *= 1.6  # Solar積極的
        modified_probs[:, melasma_idx] *= 0.85  # Melasma調整

        # 正規化
        modified_probs = F.normalize(modified_probs, p=1, dim=1)

        # 閾値ベース予測
        probs = modified_probs[0]

        if probs[solar_idx] > 0.22:
            prediction_idx = solar_idx
        elif probs[adm_idx] > 0.45:
            prediction_idx = adm_idx
        else:
            prediction_idx = torch.argmax(probs).item()

        predicted_class = self.class_names[prediction_idx]
        confidence = probs[prediction_idx].item() * 100

        # 結果の整形
        result = {
            'class': predicted_class,
            'class_jp': self.class_names_jp[predicted_class],
            'confidence': confidence,
            'probabilities': {
                name: probs[i].item() * 100
                for i, name in enumerate(self.class_names)
            }
        }

        # 表示
        if show_probabilities:
            print(f"\n📊 予測結果:")
            print(f"   クラス: {predicted_class} ({self.class_names_jp[predicted_class]})")
            print(f"   信頼度: {confidence:.1f}%")
            print(f"\n   各クラスの確率:")
            for name in self.class_names:
                prob = result['probabilities'][name]
                bar = '█' * int(prob / 2)
                print(f"   {name:20s}: {prob:5.1f}% {bar}")

        return result

    def predict_batch(self, image_folder, output_csv=None):
        """
        フォルダ内の全画像を推論

        Args:
            image_folder: 画像フォルダのパス
            output_csv: 結果を保存するCSVファイルのパ���

        Returns:
            list: 全画像の予測結果
        """
        results = []
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}

        image_files = [
            f for f in Path(image_folder).iterdir()
            if f.suffix.lower() in image_extensions
        ]

        print(f"\n🔍 {len(image_files)}枚の画像を処理します...")

        for i, image_path in enumerate(image_files, 1):
            print(f"\n[{i}/{len(image_files)}] {image_path.name}")

            try:
                result = self.predict(str(image_path), show_probabilities=False)
                result['filename'] = image_path.name
                results.append(result)

                print(f"   → {result['class']} ({result['confidence']:.1f}%)")
            except Exception as e:
                print(f"   ❌ エラー: {e}")
                results.append({
                    'filename': image_path.name,
                    'class': 'ERROR',
                    'confidence': 0,
                    'error': str(e)
                })

        # CSV出力
        if output_csv and results:
            with open(output_csv, 'w', newline='', encoding='utf-8') as f:
                fieldnames = ['filename', 'class', 'class_jp', 'confidence']
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()

                for result in results:
                    if 'error' not in result:
                        writer.writerow({
                            'filename': result['filename'],
                            'class': result['class'],
                            'class_jp': result.get('class_jp', ''),
                            'confidence': f"{result['confidence']:.2f}"
                        })

            print(f"\n✅ 結果を {output_csv} に保存しました")

        return results


def main():
    parser = argparse.ArgumentParser(description='皮膚病変分類推論')
    parser.add_argument('--image', type=str, help='推論する画像ファイルのパス')
    parser.add_argument('--batch', type=str, help='バッチ推論する画像フォルダのパス')
    parser.add_argument('--output', type=str, default='results.csv', help='バッチ推論結果の出力CSVファイル')
    parser.add_argument('--model-dir', type=str, default='models/', help='モデルファイルのディレクトリ')

    args = parser.parse_args()

    # 予測器の初期化
    print(f"🚀 皮膚病変分類システムを起動中...")
    print(f"   デバイス: {device}")

    predictor = SkinLesionPredictor(model_dir=args.model_dir)

    # 単一画像推論
    if args.image:
        if not os.path.exists(args.image):
            print(f"❌ エラー: ファイルが見つかりません: {args.image}")
            return

        predictor.predict(args.image, show_probabilities=True)

    # バッチ推論
    elif args.batch:
        if not os.path.isdir(args.batch):
            print(f"❌ エラー: フォルダが見つかりません: {args.batch}")
            return

        predictor.predict_batch(args.batch, output_csv=args.output)

    else:
        print("使い方:")
        print("  単一画像: python predict.py --image path/to/image.jpg")
        print("  バッチ:   python predict.py --batch path/to/folder --output results.csv")


if __name__ == '__main__':
    main()
