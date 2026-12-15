# 🤖 ERP AI Integration — Smart Sales Recommendations

[![CI](https://github.com/Mustafa-AbdElAziz-Mohamed/erp_ai_integration/actions/workflows/ci.yml/badge.svg)](https://github.com/Mustafa-AbdElAziz-Mohamed/erp_ai_integration/actions/workflows/ci.yml)

## What This Project Does
Integrates AI into an ERP workflow (Odoo-style).  
When a sales rep opens a customer record, the system automatically provides:

1. **Churn Risk Score** — Will this customer leave? (Low / Medium / High)
2. **Product Recommendations** — What should we try to sell them?
3. **Optimal Discount** — What discount should we offer to close the deal?

All delivered via a **REST API** that any ERP system (Odoo, SAP, etc.) can call.

## System Architecture

```
┌─────────────────────────────────────────────────────┐
│                   ODOO ERP                          │
│   Sales Rep opens Customer Record                   │
│   → Odoo calls: POST /api/v1/recommend              │
└──────────────────────┬──────────────────────────────┘
                       │ HTTP POST
                       ▼
┌─────────────────────────────────────────────────────┐
│              AI RECOMMENDATION ENGINE               │
│                                                     │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────┐  │
│  │ Churn Model  │  │ Discount     │  │ Product  │  │
│  │ (Random      │  │ Optimizer    │  │ Recomm.  │  │
│  │  Forest)     │  │ (Gradient    │  │ Engine   │  │
│  │              │  │  Boosting)   │  │          │  │
│  └──────────────┘  └──────────────┘  └──────────┘  │
└──────────────────────┬──────────────────────────────┘
                       │ JSON Response
                       ▼
┌─────────────────────────────────────────────────────┐
│              SALES REP SEES:                        │
│  • Churn Risk: HIGH (74%)                           │
│  • Action: Priority outreach + loyalty discount     │
│  • Recommend: Security Module — 15% off → $2,550    │
│  • Recommend: Training Package — 10% off → $1,350   │
└─────────────────────────────────────────────────────┘
```

## How to Run

### Step 1: Train the models
```bash
pip install -r requirements.txt
python erp_ai.py
```

### Step 2: Start the API
```bash
python erp_api.py
```

### Step 3: Call the API (simulates Odoo calling it)
```bash
curl -X POST http://localhost:5001/api/v1/recommend \
  -H "Content-Type: application/json" \
  -d '{
    "customer_id":     "CUST-001",
    "tenure_months":   24,
    "total_spent":     50000,
    "num_orders":      15,
    "last_order_days": 30,
    "satisfaction":    4,
    "tier":            "Gold",
    "industry":        "Technology"
  }'
```

### Response:
```json
{
  "customer_id": "CUST-001",
  "churn_probability": 0.182,
  "risk_level": "LOW",
  "action": "Standard account management",
  "recommendations": [
    {
      "product_id": "P005",
      "product_name": "Security Module",
      "base_price": 3000,
      "recommended_discount": 8,
      "final_price": 2760.0
    }
  ]
}
```

## The 3 AI Models

### Model 1: Churn Predictor (Random Forest)
- **Input**: tenure, total spent, orders, satisfaction, tier, industry
- **Output**: probability of churn (0–1) + risk level
- **Accuracy**: ~80% (on synthetic data whose churn labels are generated from a hand-written formula over the training features — a workflow demonstration, not a real-world performance claim)

### Model 2: Discount Optimizer (Gradient Boosting)
- **Input**: customer profile + product quantity
- **Output**: recommended discount % (0–20%)
- **Metric**: MAE < 3%

### Model 3: Product Recommender
- **Input**: customer purchase history matrix
- **Logic**: recommend products with high global popularity but low personal purchase rate
- **Upgrade path**: replace with SVD collaborative filtering for production

## How This Connects to Odoo
In a real Odoo implementation, this API call would be placed in:
```python
# Inside an Odoo Python module (models/sale_order.py)
@api.onchange('partner_id')
def _onchange_partner_ai_recommendations(self):
    if self.partner_id:
        response = requests.post(
            'http://ai-engine/api/v1/recommend',
            json=self._build_customer_payload()
        )
        self.ai_recommendations = response.json()
```

## Files
| File | Description |
|---|---|
| `erp_ai.py` | Train models + demo predictions |
| `erp_api.py` | Flask REST API server |
| `erp_ai_models.pkl` | Saved trained models |
| `erp_ai_insights.png` | Churn analysis charts |

## Author
Mustafa Abdelaziz — AI & Data Engineer | Odoo Developer
https://github.com/Mustafa-AbdElAziz-Mohamed

> **Data disclosure:** all customer data in this project is synthetic/demo data generated in `erp_ai.py`; the reported metrics are on that synthetic data and do not represent production performance.
