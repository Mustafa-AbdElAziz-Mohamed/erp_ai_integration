"""
ERP AI Integration — REST API
==============================
Simulates how Odoo calls the AI engine via HTTP.
Odoo sends: customer_id → API returns: churn risk + recommendations + discount

Run: python erp_api.py
"""

from flask import Flask, request, jsonify
import os
import pickle
import numpy as np

app = Flask(__name__)

def load_models():
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'erp_ai_models.pkl')
    with open(model_path, 'rb') as f:
        return pickle.load(f)

try:
    bundle          = load_models()
    churn_model     = bundle['churn_model']
    discount_model  = bundle['discount_model']
    le_tier         = bundle['le_tier']
    le_industry     = bundle['le_industry']
    purchase_matrix = bundle['purchase_matrix']
    products        = bundle['products']
    MODEL_LOADED    = True
    MODEL_ERROR     = None
except Exception as exc:  # keep API up so /health can report the problem
    MODEL_LOADED = False
    MODEL_ERROR  = f'{type(exc).__name__}: {exc}'


def get_recommendations(customer_row, top_n=3):
    cid = customer_row['customer_id']
    if cid in purchase_matrix.index:
        customer_purchases = purchase_matrix.loc[cid]
        global_popularity  = purchase_matrix.sum()
        opportunity_score  = global_popularity - customer_purchases * 3
        return opportunity_score.nlargest(top_n).index.tolist()
    return list(purchase_matrix.sum().nlargest(top_n).index)


@app.route('/api/v1/health', methods=['GET'])
def health():
    status = 'ok' if MODEL_LOADED else 'degraded'
    return jsonify({'status': status, 'model_loaded': MODEL_LOADED, 'model_error': MODEL_ERROR}), (200 if MODEL_LOADED else 503)


@app.route('/api/v1/recommend', methods=['POST'])
def recommend():
    """
    Called by Odoo when a sales rep opens a customer record.
    Input : { "customer_id": "CUST-001", "tenure_months": 24, ... }
    Output: churn risk + product recommendations + discounts
    """
    if not MODEL_LOADED:
        return jsonify({'error': 'Models not loaded. Run erp_ai.py first.'}), 500

    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not data:
        return jsonify({'error': 'JSON body required'}), 400

    required = ['customer_id', 'tenure_months', 'total_spent', 'num_orders',
                'last_order_days', 'satisfaction', 'tier', 'industry']
    missing  = [k for k in required if k not in data]
    if missing:
        return jsonify({'error': f'Missing fields: {missing}'}), 400

    numeric = ['tenure_months', 'total_spent', 'num_orders', 'last_order_days', 'satisfaction']
    bad = [k for k in numeric if not isinstance(data[k], (int, float)) or isinstance(data[k], bool)]
    if bad:
        return jsonify({'error': f'Fields must be numbers: {bad}'}), 400
    if not all(isinstance(data[k], str) for k in ('customer_id', 'tier', 'industry')):
        return jsonify({'error': 'customer_id, tier and industry must be strings'}), 400

    # Encode categoricals
    try:
        tier_enc     = le_tier.transform([data['tier']])[0]
        industry_enc = le_industry.transform([data['industry']])[0]
    except ValueError as e:
        return jsonify({'error': f'Unknown category: {str(e)}'}), 400

    # Churn prediction
    feat_churn  = [[data['tenure_months'], data['total_spent'], data['num_orders'],
                    data['last_order_days'], data['satisfaction'], tier_enc, industry_enc]]
    churn_prob  = float(churn_model.predict_proba(feat_churn)[0][1])
    risk_level  = 'HIGH' if churn_prob > 0.6 else 'MEDIUM' if churn_prob > 0.3 else 'LOW'

    # Product recommendations + discounts
    cid           = data['customer_id']
    rec_prods     = (purchase_matrix.sum().nlargest(3).index.tolist()
                     if cid not in purchase_matrix.index
                     else (purchase_matrix.sum() - purchase_matrix.loc[cid]*3).nlargest(3).index.tolist())

    recommendations = []
    for pid in rec_prods:
        feat_disc = [[data['tenure_months'], data['total_spent'], data['num_orders'],
                      data['satisfaction'], tier_enc, 1]]
        disc      = max(0, min(20, round(float(discount_model.predict(feat_disc)[0]))))
        recommendations.append({
            'product_id':            pid,
            'product_name':          products[pid]['name'],
            'base_price':            products[pid]['base_price'],
            'recommended_discount':  disc,
            'final_price':           round(products[pid]['base_price'] * (1 - disc/100), 2)
        })

    return jsonify({
        'customer_id':       cid,
        'churn_probability': round(churn_prob, 3),
        'risk_level':        risk_level,
        'action':           ('Priority outreach + discount' if risk_level == 'HIGH'
                             else 'Upsell opportunity' if risk_level == 'MEDIUM'
                             else 'Standard account management'),
        'recommendations':   recommendations
    })


if __name__ == '__main__':
    print("\n  ERP AI API running → http://localhost:5001")
    print("\n  Test example:")
    print("  curl -X POST http://localhost:5001/api/v1/recommend \\")
    print("    -H 'Content-Type: application/json' \\")
    print("    -d '{\"customer_id\":\"CUST-001\",\"tenure_months\":24,")
    print("         \"total_spent\":50000,\"num_orders\":15,")
    print("         \"last_order_days\":30,\"satisfaction\":4,")
    print("         \"tier\":\"Gold\",\"industry\":\"Technology\"}'")
    app.run(debug=os.environ.get('FLASK_DEBUG') == '1', port=5001)
