# インストールガイド

[← README](../README.md)

- [Windows：インストーラ](#windowsインストーラ)
- [Windows：ポータブル版](#windowsポータブル版)
- [Windows：ソースから実行](#windowsソースから実行)
- [macOS / Linux](#macos--linux)
- [設定とデータの保存先](#設定とデータの保存先)
- [トラブルシューティング](#トラブルシューティング)

インストーラとポータブル版は、ソースから作成します（[開発ガイド：Windows インストーラの作成](development.md#windows-インストーラの作成)）。
作成すると `dist\` に次のファイルができます。

| ファイル | 内容 |
|---|---|
| `IEM_Measure-<バージョン>-setup.exe` | インストーラ（約 55 MB） |
| `IEM_Measure-<バージョン>-win64-portable.zip` | ポータブル版（約 80 MB） |

## Windows：インストーラ

`IEM_Measure-<バージョン>-setup.exe` を実行します。Python は不要です。

- 既定では **ユーザー単位** でインストールします（管理者権限は不要です）。インストール時に「すべてのユーザー」も選べます。
- スタートメニューに登録します。デスクトップアイコンと、`.iemproj` ファイルの関連付け（ダブルクリックで開く）はインストール時に選べます。
- 新しいバージョンは、そのまま上書きインストールすれば更新されます。
- アンインストールは「設定 → アプリ」から行います。設定と自動保存データは残ります（[保存先](#設定とデータの保存先)）。

> インストーラには署名がないため、Windows SmartScreen の警告が出ることがあります。
> 「詳細情報」→「実行」で起動できます。

## Windows：ポータブル版

`IEM_Measure-<バージョン>-win64-portable.zip` を展開し、`IEM_Measure\IEM_Measure.exe` を実行します。

同じフォルダに `portable.txt` があるため、設定と自動保存データは `IEM_Measure\data\` に保存されます。
レジストリは使わないので、USB メモリなどに入れて持ち運べます。

## Windows：ソースから実行

1. Python 3.10 以降をインストールします（<https://www.python.org/downloads/>）。
2. リポジトリを Windows のフォルダ（例: `C:\Tools\IEM_Measure`）に clone します。

   ```bat
   git clone https://github.com/B234340/IEM_Measure.git
   ```

3. `run_windows.bat` をダブルクリックします。初回は `.venv` を作って必要なパッケージをインストールするので、数分かかります。

## macOS / Linux

```sh
git clone https://github.com/B234340/IEM_Measure.git
cd IEM_Measure
./run.sh
```

- Linux では PortAudio が必要です（例: `sudo apt install libportaudio2`）。
- macOS では初回起動時にマイクへのアクセス許可を求められます。
- macOS での動作はまだ確認していません。

## 設定とデータの保存先

| | 設定 | 自動保存（前回のセッション）・crash.log |
|---|---|---|
| インストーラ / ソース（Windows） | レジストリ `HKCU\Software\IEMMeasure` | `%APPDATA%\IEMMeasure\IEM Measure\` |
| ポータブル版 | `IEM_Measure\data\` | `IEM_Measure\data\` |
| macOS / Linux | OS 標準の設定ファイル | OS 標準のアプリデータフォルダ |

環境変数 `IEM_MEASURE_HOME` にフォルダを指定すると、設定と自動保存データの両方をそこに保存します。

## トラブルシューティング

| 症状 | 対処 |
|---|---|
| 起動しない / すぐに終了する | データフォルダ（ポータブル版は `data\`）の `crash.log` に詳細が記録されます。Issue に添付してください。 |
| 「○○ Hz はこのデバイスで使えません」と表示される | WASAPI 共有モードでは、Windows のサウンド設定（デバイスのプロパティ → 詳細）と同じサンプリング周波数しか使えません。周波数を合わせるか、排他モードを有効にしてください。デバイス設定で「(非対応)」と表示された周波数は選べません。 |
| 「デバイスが使用中か利用できません」と表示される | 排他モードで他のアプリがデバイスを使っていないか確認してください。 |
| ASIO のデバイスが出てこない | デバイス設定で「ASIO ドライバを有効にする」にチェックを入れ、アプリを再起動してください。 |
| 高域の特性がおかしい | 入力と出力に別々のデバイスを使っていると、クロックのずれで高域が不正確になります。同じオーディオインターフェースを使ってください。 |
| インストールしたのに `.iemproj` が開けない | インストール時に関連付けのチェックを外していないか確認してください。アプリから「ファイル → 開く」でも開けます。 |
