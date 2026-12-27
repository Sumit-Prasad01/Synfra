# Paired Per-Seed Win/Loss & Spread Check vs. `none`

| Cell | Wins vs none | Seed 42 Lift | Seed 100 Lift | Seed 2024 Lift | Mean Lift | Std Lift (ddof=1) | Spread Check (|mean| > std) |
|---|---:|---:|---:|---:|---:|---:|---|
| smotenc_0.5x | 3/3 | +0.0107 | +0.0194 | +0.0027 | +0.0109 | 0.0083 | Consistent (> spread) |
| smotenc_1x | 3/3 | +0.0080 | +0.0040 | +0.0026 | +0.0049 | 0.0028 | Consistent (> spread) |
| smotenc_2x | 3/3 | +0.0073 | +0.0018 | +0.0035 | +0.0042 | 0.0028 | Consistent (> spread) |
| class_weights | 0/3 | -0.0206 | -0.0152 | -0.0289 | -0.0216 | 0.0069 | Consistent (> spread) |
| tvae_0.5x | 0/3 | -0.0065 | -0.0108 | -0.0148 | -0.0107 | 0.0042 | Consistent (> spread) |
| tabddpm_0.5x | 0/3 | -0.0163 | -0.0063 | -0.0105 | -0.0110 | 0.0050 | Consistent (> spread) |
| tabddpm_1x | 0/3 | -0.0171 | -0.0047 | -0.0154 | -0.0124 | 0.0067 | Consistent (> spread) |
| tvae_1x | 0/3 | -0.0119 | -0.0034 | -0.0221 | -0.0125 | 0.0094 | Consistent (> spread) |
| ctgan_0.5x | 0/3 | -0.0206 | -0.0053 | -0.0141 | -0.0133 | 0.0077 | Consistent (> spread) |
| tabddpm_2x | 0/3 | -0.0210 | -0.0076 | -0.0210 | -0.0166 | 0.0077 | Consistent (> spread) |
| tvae_2x | 0/3 | -0.0205 | -0.0205 | -0.0293 | -0.0234 | 0.0051 | Consistent (> spread) |
| ctgan_1x | 0/3 | -0.0213 | -0.0163 | -0.0302 | -0.0226 | 0.0070 | Consistent (> spread) |
| ctgan_2x | 0/3 | -0.0354 | -0.0113 | -0.0260 | -0.0243 | 0.0121 | Consistent (> spread) |
