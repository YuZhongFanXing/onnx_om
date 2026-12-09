# 认证矩阵的资产复现

[`scripts/certification-matrix.json`](../scripts/certification-matrix.json) 固定每个案例的 ONNX、外部权重 SHA256、输入尺寸及 ATC 配置。运行器以 `--assets-root` 为基准解析相对路径；已有文件会重新核对哈希，带 `url` 的公开原图可自动下载。生成型 ONNX 和本地训练资产需要先放到矩阵指定路径，再运行矩阵。`source_url` 只标识来源，不会被当作派生图的下载地址。

以下命令以本次工作区 `/root/my_project` 为资产根目录，使用本次 CANN 环境的 Python。派生图的目标路径必须不存在；导出脚本不会覆盖已有图。

```bash
cd /root/my_project/onnx_om
ASSETS_ROOT=/root/my_project
ONNX_PYTHON=/root/my_project/var/cann-py310/bin/python
mkdir -p "$ASSETS_ROOT/var/onnx-om-matrix/arabic" "$ASSETS_ROOT/var/onnx-om-matrix/sopho" "$ASSETS_ROOT/var/onnx-om-matrix/koko"

curl -fL 'https://huggingface.co/nipponjo/tts-arabic-onnx/resolve/ab2743a274e5efbca8c2863dbe303ec18ee6593b/fp_ms.onnx' -o "$ASSETS_ROOT/var/onnx-om-matrix/arabic/fp_ms.onnx"
curl -fL 'https://huggingface.co/Sopho/sopho-poetry-tts/resolve/baf26a5416a47d08c04f4d7378726ff39c84037f/fastspeech2_sufei.onnx' -o "$ASSETS_ROOT/var/onnx-om-matrix/sopho/fastspeech2_sufei.onnx"
curl -fL 'https://huggingface.co/Sopho/sopho-poetry-tts/resolve/baf26a5416a47d08c04f4d7378726ff39c84037f/hifigan_csmsc.onnx' -o "$ASSETS_ROOT/var/onnx-om-matrix/sopho/hifigan_csmsc.onnx"
curl -fL 'https://huggingface.co/mrfakename/koko-tts-ONNX/resolve/5b0f7f58b00d0a03795f85b530239c0e676b34a6/onnx/flow_step.onnx' -o "$ASSETS_ROOT/var/onnx-om-matrix/koko/flow_step.onnx"

"$ONNX_PYTHON" scripts/extract_fastpitch_decoder.py "$ASSETS_ROOT/var/onnx-om-matrix/arabic/fp_ms.onnx" "$ASSETS_ROOT/var/onnx-om-matrix/arabic/fastpitch-decoder-128.onnx" --frames 128
"$ONNX_PYTHON" scripts/extract_fastspeech2_decoder.py "$ASSETS_ROOT/var/onnx-om-matrix/sopho/fastspeech2_sufei.onnx" "$ASSETS_ROOT/var/onnx-om-matrix/sopho/decoder-128-v2.onnx" --frames 128
"$ONNX_PYTHON" scripts/wrap_sopho_hifigan.py "$ASSETS_ROOT/var/onnx-om-matrix/sopho/hifigan_csmsc.onnx" "$ASSETS_ROOT/var/onnx-om-matrix/sopho/hifigan_csmsc_wrapped_repo.onnx"
"$ONNX_PYTHON" scripts/rewrite_linear_resize.py "$ASSETS_ROOT/var/onnx-om-matrix/koko/flow_step.onnx" "$ASSETS_ROOT/var/onnx-om-matrix/koko/flow_step_rewritten_repo.onnx"
"$ONNX_PYTHON" scripts/extract_koko_velocity.py "$ASSETS_ROOT/var/onnx-om-matrix/koko/flow_step_rewritten_repo.onnx" "$ASSETS_ROOT/var/onnx-om-matrix/koko/velocity_rewritten_repo.onnx"
```

本次原图 SHA256：Arabic FastPitch `0b39f82763dfc4c99a468e8d51ecc73e6fc02a70ef8dc0d5ed25bf18b917a1ce`；Sopho FastSpeech2 `9e58042c158a28aa8391586a42f4f83f2abc5af6640851c9414dbf731d378d9c`、HiFiGAN `eb305fdc8be9412d752063d01926cd631c9816a3bdc73fd5a831e0c131500c5f`；Koko flow step `3874fe9c27ebabb9a3f7aefe97d29c4d003bd18d728435fc14ae92222bb75a75`。运行矩阵前还会核对各派生图及其外部权重的最终 SHA256。

Matcha 的 96／512／1024 帧单步组件来自目标香橙派 `/root/models/matcha-acoustic-split-ascend310b1/`，不是公开模型下载。当前服务器已通过本机反向 SSH 端口 `127.0.0.1:22221` 取得它们；重建资产根目录时可通过仍有效的 SSH 通道复制：

```bash
mkdir -p "$ASSETS_ROOT/var/onnx-om-matrix/matcha-board"
for name in estimator_96_opt.onnx estimator_bucket_512_opt.onnx estimator_bucket_1024_opt.onnx; do
  scp -i /root/.ssh/id_ed25519_orangepi_transfer -P 22221 "root@127.0.0.1:/root/models/matcha-acoustic-split-ascend310b1/$name" "$ASSETS_ROOT/var/onnx-om-matrix/matcha-board/$name"
done
```

三图的 SHA256 依次为 `fb84abbc75f5f9731be3926952941afd957689f69c882514c1e80311929d6cd6`、`88d7051d8f9aa49a921c077990a24b0531d3b5fb2d16192786d7b7f91a26e9a2`、`59f4a1e177f2eee0b083bc0a8b10ff2f9a79087d840de2ca7800b2bb39edc377`。本地 SenseVoice 浮点导出及 Vocos 16 kHz 图也需按矩阵中的路径和哈希提供。所有模型的版权与使用条件仍以各自来源为准。
