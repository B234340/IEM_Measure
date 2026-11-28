# IEM Measure

自作イヤホン（IEM）の周波数特性・歪み・インピーダンスを測るための測定ソフトです。
カップラーとオーディオインターフェースがあれば、REW と同じ同期スイープ方式で測定でき、
「L → R 連続測定」「装着し直し → 自動平均」など IEM の測定でよく使う手順をボタン一つで行えます。

Windows をメインに開発しています（macOS / Linux でも Python から起動できます）。画面は日本語です。

![周波数特性の画面（デモモード）](docs/images/frequency_response.png)

## 特長

**測定**
- 同期スイープ（Novak 方式）でインパルス応答を測り、周波数特性・位相・群遅延・THD・各次高調波（H2〜H5）を一度に算出
- L → R の連続測定、装着し直しながらの複数回測定と L/R ごとの自動平均
- インピーダンス測定（直列抵抗を使う 2 チャンネル方式）
- 空間特性測定（左右 2 マイクでクロストーク・L/R マッチング・ILD / ITD）
- 音場測定（スピーカー / 部屋の RT60・C50 / C80 / D50）
- 過渡応答（ステップ応答・包絡線減衰・CSD）
- ループバック基準でインターフェースの特性と遅延の揺らぎを除去（任意）

**校正**
- マイク校正ファイル（`.mic`、UMIK などの 2 列テキスト）とカップラー補正
- カップラー付属の校正フォルダ（`.mic` + カップラー情報 `.xls` / `.xlsx`）をまとめて読み込み
- 94 / 114 dB 校正器、またはマイク感度からの SPL 校正

**表示・データ**
- スムージング（1/48〜1/1 oct）、正規化（1 kHz / 500 Hz / 任意周波数 / 300 Hz–3 kHz 平均）、ターゲットとの差分表示
- トレースの平均・差分・オフセット、解析窓を変えての再解析
- プロジェクト保存（IR を含む全データ）、REW テキスト / AutoEQ・squig.link 形式 CSV の入出力、IR の WAV 出力
- ハードウェアなしで試せるデモモード（仮想 IEM を測定）

<table>
<tr>
<td><img src="docs/images/distortion.png" alt="歪み (THD) の画面"></td>
<td><img src="docs/images/impedance.png" alt="インピーダンスの画面"></td>
</tr>
<tr><td align="center">歪み (THD)</td><td align="center">インピーダンス</td></tr>
</table>

※ スクリーンショットはデモモード（シミュレーション）で測定したものです。

## 動作環境

| | |
|---|---|
| OS | Windows 10 / 11（64 bit、メイン）、macOS、Linux |
| 必要なもの | IEC 60318-4（711）互換などのカップラーと測定マイク、入出力を備えたオーディオインターフェース |
| ドライバ | Windows は WASAPI または ASIO を推奨 |
| ソースから実行する場合 | Python 3.10 以降 |

## はじめかた

1. **インストール**：[インストールガイド](docs/installation.md) を参照してください。
   Windows ではインストーラ（`setup.exe`）またはポータブル版（zip）を使います。どちらもソースからビルドして作成します。
2. **デモモードで試す**：「オーディオデバイス設定…」でドライバに「シミュレーション (デモ)」を選び、
   **測定開始**（F5）を押すと、ハードウェアなしで一通りの操作を試せます。
3. **実際に測る**：[測定ガイド](docs/measurement-guide.md) の手順で、配線 → デバイス設定 → レベル確認 → 校正 → 測定 と進めます。

> 出力レベルの初期値は -20 dBFS です。IEM は感度が高いので、上げるときは少しずつ上げてください。

## ドキュメント

| ドキュメント | 内容 |
|---|---|
| [インストールガイド](docs/installation.md) | インストーラ / ポータブル版 / ソースからの実行、設定の保存先、トラブルシューティング |
| [測定ガイド](docs/measurement-guide.md) | 配線、デバイス設定、校正（マイク補正とカップラー補正の違い）、周波数特性・歪みの測定、表示とトレース操作 |
| [応用測定](docs/advanced-measurements.md) | インピーダンス、空間特性、過渡応答、音場（スピーカー / 部屋） |
| [ファイル形式](docs/file-formats.md) | プロジェクト、エクスポート / インポートの形式 |
| [技術メモ](docs/technical-notes.md) | スイープ・逆畳み込み・各解析の計算方法と検証 |
| [開発ガイド](docs/development.md) | 開発環境、テスト、Windows インストーラの作成、ソースの構成 |
| [変更履歴](CHANGELOG.md) | バージョンごとの変更点 |

## 現在の状況

- バージョン 0.1.0。Windows 上でビルド・インストール・アンインストール・自動テストを確認しています。
- 実機（カップラー + オーディオインターフェース）での測定結果の検証は進行中です。
- macOS と ASIO ドライバでの動作は未確認です。
- インストーラには署名がないため、初回起動時に Windows SmartScreen の警告が出ます
  （「詳細情報」→「実行」で起動できます）。

不具合の報告や要望は [Issues](https://github.com/B234340/IEM_Measure/issues) へお願いします。

## English summary

IEM Measure is a measurement tool for DIY in-ear monitors: frequency response, phase, THD/harmonics,
impedance, crosstalk/channel matching, transient response and room acoustics, using synchronized
exponential sweeps (Novak) like REW. It supports mic/coupler calibration files, SPL calibration,
re-seating with automatic averaging, and REW / AutoEQ (squig.link) compatible import and export.
Windows is the main platform; macOS and Linux run from source (Python + Qt). The UI is in Japanese.
