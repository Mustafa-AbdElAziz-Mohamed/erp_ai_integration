"""
ERP AI Integration — Smart Product Recommendations for Odoo-style ERP
=======================================================================
Author : Mustafa Abdelaziz
Goal   : Simulate an AI recommendation engine integrated into ERP workflows.
         When a sales rep selects a customer, the system recommends:
           1. Products they are likely to buy (collaborative filtering)
           2. Optimal discount to offer (regression model)
           3. Customer risk score (churn prediction)
         All via a REST API — exactly how it would plug into Odoo.
"""

# ─────────────────────────────────────────
# STEP 1: Imports
# ─────────────────────────────────────────
import numpy as np
import pandas as pd
import json
import pickle
import sqlite3
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

print("=" * 65)
print("  ERP AI INTEGRATION — Smart Sales Recommendations")
print("=" * 65)

# ─────────────────────────────────────────
# STEP 2: Generate ERP-style Data
# ─────────────────────────────────────────
print("\n  STEP 2 — Generating ERP Data...")

np.random.seed(42)
N_CUSTOMERS  = 200
N_PRODUCTS   = 10
N_ORDERS     = 2000

products = {
    'P001': {'name': 'Software License',   'category': 'Software',  'base_price': 5000},
    'P002': {'name': 'Premium Support',    'category': 'Service',   'base_price': 2000},
    'P003': {'name': 'Training Package',   'category': 'Service',   'base_price': 1500},
    'P004': {'name': 'Cloud Storage 1TB',  'category': 'Cloud',     'base_price': 800},
    'P005': {'name': 'Security Module',    'category': 'Software',  'base_price': 3000},
    'P006': {'name': 'Mobile App License', 'category': 'Software',  'base_price': 1200},
    'P007': {'name': 'API Access Annual',  'category': 'Cloud',     'base_price': 2500},
    'P008': {'name': 'Consulting Day',     'category': 'Service',   'base_price': 1800},
    'P009': {'name': 'Hardware Bundle',    'category': 'Hardware',  'base_price': 4000},
    'P010': {'name': 'Analytics Add-on',   'category': 'Software',  'base_price': 900},
}
product_ids = list(products.keys())

# Customer master data
customer_data = []
for i in range(1, N_CUSTOMERS + 1):
    tenure        = np.random.randint(1, 60)          # months
    total_spent   = np.random.randint(5000, 200000)
    num_orders    = np.random.randint(1, 50)
    last_order_days = np.random.randint(1, 365)
    satisfaction  = np.random.randint(1, 6)
    tier          = np.random.choice(['Gold', 'Silver', 'Bronze'], p=[0.2, 0.3, 0.5])
    industry      = np.random.choice(['Technology', 'Finance', 'Healthcare', 'Retail', 'Government'])

    # Churn label — likely to churn if: low satisfaction, long since last order, low spend
    churn_score = (
        (6 - satisfaction) * 0.15 +
        (last_order_days / 365) * 0.25 +
        (1 - min(total_spent / 200000, 1)) * 0.15 +
        np.random.uniform(0, 0.1)
    )
    will_churn = int(churn_score > 0.45)

    customer_data.append({
        'customer_id':      f'CUST-{i:03d}',
        'tenure_months':    tenure,
        'total_spent':      total_spent,
        'num_orders':       num_orders,
        'last_order_days':  last_order_days,
        'satisfaction':     satisfaction,
        'tier':             tier,
        'industry':         industry,
        'will_churn':       will_churn,
    })

df_customers = pd.DataFrame(customer_data)

# Order history (for recommendation engine)
orders = []
for _ in range(N_ORDERS):
    cust_id    = f'CUST-{np.random.randint(1, N_CUSTOMERS+1):03d}'
    prod_id    = np.random.choice(product_ids)
    discount   = np.random.choice([0, 5, 10, 15, 20])
    qty        = np.random.randint(1, 5)
    cust_tier  = df_customers[df_customers['customer_id']==cust_id]['tier'].values[0]
    orders.append({
        'customer_id': cust_id,
        'product_id':  prod_id,
        'quantity':    qty,
        'discount_pct': discount,
    })

df_orders = pd.DataFrame(orders)
print(f"  Customers : {len(df_customers)}")
print(f"  Products  : {len(products)}")
print(f"  Orders    : {len(df_orders)}")
print(f"  Churn rate: {df_customers['will_churn'].mean()*100:.1f}%")

# ─────────────────────────────────────────
# STEP 3: MODEL A — Churn Prediction
# ─────────────────────────────────────────
print("\n  STEP 3 — Model A: Churn Prediction")

le_tier     = LabelEncoder()
le_industry = LabelEncoder()
df_customers['tier_enc']     = le_tier.fit_transform(df_customers['tier'])
df_customers['industry_enc'] = le_industry.fit_transform(df_customers['industry'])

churn_features = [
    'tenure_months', 'total_spent', 'num_orders',
    'last_order_days', 'satisfaction', 'tier_enc', 'industry_enc'
]

X_churn = df_customers[churn_features]
y_churn = df_customers['will_churn']
X_tr, X_te, y_tr, y_te = train_test_split(X_churn, y_churn, test_size=0.2, random_state=42)

churn_model = RandomForestClassifier(n_estimators=100, random_state=42)
churn_model.fit(X_tr, y_tr)
churn_acc = accuracy_score(y_te, churn_model.predict(X_te))
print(f"  Churn Model Accuracy: {churn_acc*100:.1f}%")

# ─────────────────────────────────────────
# STEP 4: MODEL B — Discount Optimizer
# ─────────────────────────────────────────
print("  STEP 4 — Model B: Optimal Discount Predictor")

# Merge orders with customer data
df_train = df_orders.merge(df_customers, on='customer_id')
df_train['tier_enc']     = le_tier.transform(df_train['tier'])
df_train['industry_enc'] = le_industry.transform(df_train['industry'])

discount_features = [
    'tenure_months', 'total_spent', 'num_orders',
    'satisfaction', 'tier_enc', 'quantity'
]

X_disc = df_train[discount_features]
y_disc = df_train['discount_pct']
X_tr2, X_te2, y_tr2, y_te2 = train_test_split(X_disc, y_disc, test_size=0.2, random_state=42)

discount_model = GradientBoostingRegressor(n_estimators=100, random_state=42)
discount_model.fit(X_tr2, y_tr2)
disc_mae = mean_absolute_error(y_te2, discount_model.predict(X_te2))
print(f"  Discount Model MAE: {disc_mae:.2f}%")

# ─────────────────────────────────────────
# STEP 5: RECOMMENDATION ENGINE
# ─────────────────────────────────────────
print("  STEP 5 — Building Recommendation Engine")

# Build customer-product purchase matrix
purchase_matrix = df_orders.groupby(
    ['customer_id', 'product_id']
)['quantity'].sum().unstack(fill_value=0)

# For each customer: find top products they haven't bought much of
def get_product_recommendations(customer_id, top_n=3):
    """
    Simple popularity-based recommendation filtered by customer history.
    In production: replace with collaborative filtering (SVD/ALS).
    """
    if customer_id not in purchase_matrix.index:
        # New customer — return most popular products overall
        popularity = purchase_matrix.sum().sort_values(ascending=False)
        return popularity.head(top_n).index.tolist()

    customer_purchases = purchase_matrix.loc[customer_id]
    # Score = global popularity - own purchases (recommend less-purchased items)
    global_popularity = purchase_matrix.sum()
    opportunity_score = global_popularity - customer_purchases * 3
    top_products = opportunity_score.nlargest(top_n).index.tolist()
    return top_products

def get_ai_recommendation(customer_id):
    """
    Main AI recommendation function — as called from ERP (Odoo).
    Returns: churn risk, recommended products, optimal discount.
    """
    cust = df_customers[df_customers['customer_id'] == customer_id]
    if cust.empty:
        return {'error': f'Customer {customer_id} not found'}

    cust = cust.iloc[0]

    # 1. Churn risk
    feat_churn = [[
        cust['tenure_months'], cust['total_spent'], cust['num_orders'],
        cust['last_order_days'], cust['satisfaction'],
        cust['tier_enc'], cust['industry_enc']
    ]]
    churn_prob = churn_model.predict_proba(feat_churn)[0][1]

    if churn_prob > 0.6:
        risk_level = 'HIGH'
    elif churn_prob > 0.3:
        risk_level = 'MEDIUM'
    else:
        risk_level = 'LOW'

    # 2. Product recommendations
    rec_products = get_product_recommendations(customer_id)
    rec_details  = [{'id': p, 'name': products[p]['name'],
                     'price': products[p]['base_price']} for p in rec_products]

    # 3. Optimal discount per product
    for prod in rec_details:
        feat_disc = [[
            cust['tenure_months'], cust['total_spent'], cust['num_orders'],
            cust['satisfaction'], cust['tier_enc'], 1
        ]]
        raw_disc = discount_model.predict(feat_disc)[0]
        prod['recommended_discount'] = max(0, min(20, round(raw_disc)))

    return {
        'customer_id':      customer_id,
        'customer_tier':    cust['tier'],
        'industry':         cust['industry'],
        'churn_probability': round(float(churn_prob), 3),
        'risk_level':       risk_level,
        'recommendations':  rec_details,
        'action': (
            'Offer loyalty discount + personal call' if risk_level == 'HIGH'
            else 'Standard upsell outreach' if risk_level == 'MEDIUM'
            else 'Standard account management'
        )
    }

# ─────────────────────────────────────────
# STEP 6: Save Models & Test
# ─────────────────────────────────────────
models_bundle = {
    'churn_model':    churn_model,
    'discount_model': discount_model,
    'le_tier':        le_tier,
    'le_industry':    le_industry,
    'purchase_matrix': purchase_matrix,
    'products':       products,
}
with open('erp_ai_models.pkl', 'wb') as f:
    pickle.dump(models_bundle, f)
print("\n  Models saved → erp_ai_models.pkl")

print("\n" + "=" * 65)
print("  DEMO — ERP AI Recommendations")
print("=" * 65)

test_customers = ['CUST-001', 'CUST-050', 'CUST-100', 'CUST-NEW']
for cid in test_customers:
    result = get_ai_recommendation(cid)
    print(f"\n  Customer : {result.get('customer_id', cid)}")
    if 'error' in result:
        print(f"  {result['error']}")
        continue
    print(f"  Tier     : {result['customer_tier']} | Industry: {result['industry']}")
    print(f"  Churn    : {result['churn_probability']*100:.0f}% [{result['risk_level']} RISK]")
    print(f"  Action   : {result['action']}")
    print(f"  Recommendations:")
    for r in result['recommendations']:
        print(f"    → {r['name']:25s} ${r['price']:,}   Discount: {r['recommended_discount']}%")

# ─────────────────────────────────────────
# STEP 7: Visualise
# ─────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle('ERP AI Integration — Insights', fontsize=13, fontweight='bold')

# Churn distribution
churn_counts = df_customers['will_churn'].value_counts()
axes[0].bar(['Will Stay', 'Will Churn'], churn_counts.values,
            color=['#4CAF50', '#F44336'])
axes[0].set_title('Customer Churn Prediction')
axes[0].set_ylabel('Number of Customers')

# Churn by tier
tier_churn = df_customers.groupby('tier')['will_churn'].mean() * 100
axes[1].bar(tier_churn.index, tier_churn.values,
            color=['#FFD700', '#C0C0C0', '#CD7F32'])
axes[1].set_title('Churn Rate by Tier (%)')
axes[1].set_ylabel('Churn Rate (%)')

# Feature importance — churn model
importances = pd.Series(churn_model.feature_importances_, index=churn_features)
importances.sort_values().plot(kind='barh', ax=axes[2], color='#3F51B5')
axes[2].set_title('Churn — Feature Importance')
axes[2].set_xlabel('Importance')

plt.tight_layout()
plt.savefig('erp_ai_insights.png', dpi=120, bbox_inches='tight')
plt.close()
print("\n  erp_ai_insights.png saved")
print("\n  Done! Files: erp_ai_models.pkl | erp_ai_insights.png")
