# テスト

リポジトリ内のデータだけで動くテストです（GPU・外部コーパス不要）。

```bash
uv run python tests/test_layout_unit.py
uv run python tests/test_packer_integration.py
uv run python tests/test_profiles_unit.py
```

GPU と `models/official_v2/`（または `models/official/`）を使った検証は、`examples/` と [チュートリアル](../docs/tutorial.md) の CLI 手順で行います。