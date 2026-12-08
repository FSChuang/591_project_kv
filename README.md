# B2 方法獨立封裝

此目錄把目前研究中使用的 **Frozen B2** 方法整理為一個獨立、唯讀的
source snapshot。建立此目錄時沒有移動、覆寫或修改任何原始 B2 檔案，也沒有
改變正在執行的實驗。

B2 是內部改良的 Attention Matching baseline；它不是原始論文實作的原封重現，
也不應與外部比較中的官方 `AM-HighestAttnKeys` 或 `AM-OMP` 混為一談。

## 目錄內容

```text
b2_method_standalone/
├── README.md
├── SOURCE_MANIFEST.json
├── verify_snapshot.py
├── code/                         # B2 與 canonical solver 的 production source snapshot
├── entrypoints/                  # DEV timing 與 full-model builder 的原始入口快照
├── config/dev_multitask5k.json   # article 42 / 12-head frozen DEV 設定
└── evidence/                     # 小型 timing evidence；不含大型 payload
```

`SOURCE_MANIFEST.json` 記錄每個檔案的原始位置及 SHA-256。所有列入 manifest
的檔案都是 byte-for-byte 複本。

## B2 的實際方法

對每個 KV head，B2 使用下列流程：

1. 使用原始 post-RoPE Key 作為 source feature。
2. 由歷史 reference queries 計算 source exposure，權重為
   `0.9 * mean_attention + 0.1 / source_count`。
3. 在 raw-Key 空間執行 flat weighted K-means；production 預設為 12 次 Lloyd
   iterations、固定 seed 0。
4. 對固定 partition 執行 source-centered SM Key reconstruction。
5. 以 NABC/IPF 校準歷史 attention mass。
6. 使用 historical-only ridge regression 重建 Values。
7. 編譯為 synthetic K、V 與 mass bias。

完整全模型 B2 還會在每層的三個候選容量
`[round(0.5t), t, round(1.5t)]` 間配置八個 KV heads。`B2Env.alloc_levels`
使用 reference reconstruction error 與 output-projection-derived head weights進行
固定的 C-original allocation；它不是跨任意新文件重新最佳化的通用 allocator。

## 主要函式索引

| 功能 | 檔案／符號 |
|---|---|
| B2 環境與整體建構 | `code/b2_common.py::B2Env` |
| 三級候選與重用 | `B2Env.level_candidates`, `B2Env.build_reuse` |
| Head 配額 | `B2Env.alloc_levels` |
| Head 權重 | `B2Env.w_orig` |
| Flat weighted K-means | `code/fast_sm_opt.py::kmeans_fused` |
| SM/NABC/Value production path | `code/nabc_opt.py::BatchedFastSMNABCOptimized` |
| NABC fixed-point solver | `code/nabc_opt.py::ipf_E` |
| Integration entry point | `code/nabc_integration.py::NabcOptimized` |
| DEV 12-head timing reproduction | `entrypoints/measure_b2_multitask5k.py` |
| Frozen full-model builder | `entrypoints/build_b2_fullmodel.py` |
| Multi-task-5k full-model builder | `entrypoints/build_b2_fullmodel_multi5k.py` |

## Frozen DEV 設定

- Model: `Qwen/Qwen3-4B-Instruct-2507`
- QuALITY article: 42
- Heads: 12
- Capacities: `(375, 375, 375, 250, 250, 250, 375, 375, 375, 375, 375, 125)`
- Total atoms: 3875
- Benchmark physical accounting: 1,999,500 bytes
- Construction references: Multi-task 5k

詳細內容在 `config/dev_multitask5k.json`。

## 驗證複本

從 repository root 執行：

```bash
python research_direction_review/rg_hjkv_v8_hspp/b2_method_standalone/verify_snapshot.py
```

成功時會印出 `PASS`。此檢查同時驗證新目錄內的複本與原始來源，證明封裝沒有
改動演算法檔案。

## 執行限制

這是一份在目前 repository 內使用的獨立方法封裝，不是包含模型權重、資料集與
vendor runtime 的可攜式發行包。原始 production entrypoints 保留既有的 repository
路徑與 frozen asset 依賴，包括：

- Qwen3 checkpoint / Hugging Face cache
- compaction vendor runtime
- Stage-A cache 與 reference-query assets
- frozen full-model capacity manifests

因此 `entrypoints/` 主要用於追溯與重現既有環境；若要移出本 repository，必須另外
封裝上述資料與 runtime。這個目錄沒有複製大型 payload，也沒有宣稱目前 timing
reproduction 與歷史 Frozen B2 payload 完全數值等價；既有 evidence 的最大 FIT 差異
為 `0.0012268878`，限制保留在 `evidence/b2_timing.json`。

## 原始檔案保護

本封裝只新增 `b2_method_standalone/`。所有原始來源、checkpoint、benchmark 結果及
現有目錄結構均保持不變。
