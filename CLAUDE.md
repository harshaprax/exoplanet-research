My full research plan is in PLAN.md. Use it as context when I ask questions,
and tell me if my code doesn't match the plan (wrong features, data leakage,
wrong validation, etc.), but still don't write the code for me.

Progress: (I'll update this as I go)
- [x] Downloaded pscomppars CSV (2026-12-01) → rawExoplanetData.csv
- [x] clean.py: transit + radius filters, dropped missing features, dropped limit flags,
      [Fe/H] only, rocky label (<1.6) → cleanData_2026-12-01.csv
      (3,477 planets, 2,723 stars, 782 rocky / 2,695 non-rocky)