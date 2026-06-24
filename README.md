## Experimental Results

### Question-Type Accuracy

| Question Type | Accuracy |
|---------------|----------|
| YES_NO | 60.5% |
| LOCALIZATION | 0.0% |
| ATTRIBUTE | 0.0% |
| MULTI_PATHOLOGY | 0.0% |

### Representation Analysis

- PCA analysis of CLS embeddings showed substantial overlap between successful yes/no predictions and failed localization predictions.
- UMAP analysis of mean patch embeddings showed no clear clustering of localization failures.
- Patch variance remained similar across question types.

### Attention Analysis

Mean attention entropy remained comparable across question types:

| Question Type | Mean Entropy |
|---------------|--------------|
| YES_NO | 5.615 |
| LOCALIZATION | 5.590 |
| ATTRIBUTE | 5.598 |
| MULTI_PATHOLOGY | 5.611 |

This suggests localization failures are not primarily explained by diffuse attention in the final vision transformer layer.

### Current Conclusion

BLIP-VQA demonstrates moderate performance on binary diagnostic questions but fails completely on localization questions. Initial representation and attention analyses suggest that localization failure may arise from vision-language alignment or answer generation mechanisms rather than simple representation collapse.
