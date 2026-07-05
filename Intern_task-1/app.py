"""
Flask Application – Employee Survival Prediction System
========================================================
Backend-only scientific overhaul. All API endpoints and response formats
remain backward compatible with the existing frontend.
"""

import os
import json
import logging
import traceback
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

from models.data_processor import validate_dataset, get_survival_data, get_dataset_summary
from models.survival_models import (
    fit_kaplan_meier, kaplan_meier_plot,
    fit_cox_ph, cox_predict_survival, cox_predict_median, cox_predict_risk,
    fit_rsf, rsf_predict_survival, rsf_predict_risk, rsf_predict_median,
    plot_employee_survival, assign_resignation_cluster, assign_risk_category
)
from models.explainability import (
    compute_shap_values, global_shap_plot, employee_shap_plot, get_top_reasons,
    generate_detailed_explanation
)
from models.evaluation import compute_cox_c_index, compute_rsf_c_index, compare_models
from models.training import train_pipeline
from models.metrics import compute_prediction_uncertainty, compute_cox_hazard_ratios
from models.prediction import determine_model_source
from models.persistence import save_models
from models.report import generate_evaluation_report

# ===================== LOGGING SETUP =====================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger('app')

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50 MB max upload
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(__file__), 'uploads')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('outputs', exist_ok=True)

# ===================== In-Memory State =====================
# Stores trained models and results between requests
state = {
    'df': None,
    'X': None,
    'T': None,
    'E': None,
    'employee_info': None,
    'cph': None,
    'rsf': None,
    'kmf': None,
    'shap_values': None,
    'shap_X': None,
    'shap_explainer': None,
    'predictions': None,
    'model_comparison': None,
    'scaler': None,
    'trained': False,
    # New fields from scientific overhaul
    'train_result': None,
    'risk_thresholds': None,
    'ensemble_weights': None,
    'hazard_ratios': None,
}


class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder for numpy types."""
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        elif isinstance(obj, (np.floating,)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, pd.Timestamp):
            return obj.isoformat()
        elif pd.isna(obj):
            return None
        return super().default(obj)


app.json_encoder = NumpyEncoder


def _jsonify_safe(data):
    """Safe JSON response with numpy handling."""
    return app.response_class(
        response=json.dumps(data, cls=NumpyEncoder, default=str),
        status=200,
        mimetype='application/json'
    )


# ===================== Routes =====================

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/upload', methods=['POST'])
def upload_dataset():
    """Upload and validate a CSV or Excel dataset."""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        fname_lower = file.filename.lower()
        allowed_ext = ('.csv', '.xlsx', '.xls')
        if not fname_lower.endswith(allowed_ext):
            return jsonify({'error': 'Supported formats: CSV, XLSX, XLS'}), 400

        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Read file based on extension
        if fname_lower.endswith('.csv'):
            df = pd.read_csv(filepath)
        else:
            df = pd.read_excel(filepath, engine='openpyxl')

        logger.info(f"Dataset uploaded: {len(df)} rows, {len(df.columns)} columns")

        is_valid, message, mapped_df = validate_dataset(df)

        if not is_valid:
            return jsonify({'error': message}), 400

        state['df'] = mapped_df
        state['trained'] = False
        summary = get_dataset_summary(mapped_df)

        logger.info(f"Dataset validated: {message}")

        return _jsonify_safe({
            'success': True,
            'message': f'Dataset uploaded: {len(mapped_df)} rows, {len(mapped_df.columns)} columns. {message}',
            'summary': summary
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f'Upload failed: {str(e)}'}), 500


@app.route('/api/generate-sample', methods=['POST'])
def generate_sample():
    """Generate and load a synthetic dataset."""
    try:
        from generate_dataset import generate_dataset as gen_data

        n = request.json.get('n_employees', 1000) if request.json else 1000
        df = gen_data(n)

        filepath = os.path.join(app.config['UPLOAD_FOLDER'], 'sample_hr_data.csv')
        df.to_csv(filepath, index=False)

        state['df'] = df
        state['trained'] = False
        summary = get_dataset_summary(df)

        logger.info(f"Generated {len(df)} synthetic employees")

        return _jsonify_safe({
            'success': True,
            'message': f'Generated {len(df)} synthetic employees',
            'summary': summary
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f'Generation failed: {str(e)}'}), 500


@app.route('/api/train', methods=['POST'])
def train_models():
    """
    Train all survival models on the loaded dataset.
    Uses the new scientific pipeline with train/test split, CV, and proper evaluation.
    """
    try:
        if state['df'] is None:
            return jsonify({'error': 'No dataset loaded. Please upload a CSV first.'}), 400

        df = state['df']
        logger.info("=" * 60)
        logger.info("TRAINING STARTED via /api/train")

        # 1. Process data
        logger.info("Preprocessing data...")
        X, T, E, employee_info, scaler = get_survival_data(df)
        state['X'] = X
        state['T'] = T
        state['E'] = E
        state['employee_info'] = employee_info
        state['scaler'] = scaler
        logger.info(f"Preprocessing complete: {X.shape[0]} samples, {X.shape[1]} features")

        # 2. Run the full scientific training pipeline
        logger.info("Running training pipeline...")
        train_result = train_pipeline(X, T, E, employee_info)

        # 3. Store everything in state
        state['cph'] = train_result['cph']
        state['rsf'] = train_result['rsf']
        state['kmf'] = train_result['kmf']
        state['predictions'] = train_result['predictions']
        state['model_comparison'] = train_result['model_comparison']
        state['train_result'] = train_result
        state['risk_thresholds'] = train_result['risk_thresholds']
        state['ensemble_weights'] = train_result['ensemble_weights']
        state['hazard_ratios'] = train_result['metrics']['cox'].get('hazard_ratios', [])

        # 4. SHAP values (computed on the full feature matrix for global explainability)
        logger.info("Computing SHAP values...")
        shap_values, shap_X, explainer = compute_shap_values(train_result['rsf'], X)
        state['shap_values'] = shap_values
        state['shap_X'] = shap_X
        state['shap_explainer'] = explainer
        logger.info("SHAP computation complete")

        # 5. Save models and generate report
        logger.info("Saving models...")
        save_models(train_result, scaler, X.columns, output_dir='outputs/saved_models')

        logger.info("Generating evaluation report...")
        dataset_info = get_dataset_summary(df)
        generate_evaluation_report(
            train_result, scaler, X.columns, dataset_info, output_dir='outputs'
        )

        state['trained'] = True
        logger.info("Training pipeline complete!")

        # 6. Build response (backward compatible + new fields)
        predictions = train_result['predictions']
        comparison = train_result['model_comparison']

        return _jsonify_safe({
            'success': True,
            'message': 'All models trained successfully!',
            'model_comparison': comparison,
            'total_employees': len(predictions),
            'risk_distribution': predictions['risk_category'].value_counts().to_dict(),
            # New fields (frontend ignores these, but they're available)
            'split': train_result['split'],
            'cross_validation': {
                'cox': train_result['cross_validation']['cox'],
                'rsf': train_result['cross_validation']['rsf'],
            },
            'best_model': train_result['best_model'],
            'ensemble_weights': train_result['ensemble_weights'],
            'risk_thresholds': train_result['risk_thresholds'],
            'total_time': train_result.get('total_time', 0)
        })

    except Exception as e:
        error_tb = traceback.format_exc()
        try:
            logger.error(f"Training failed: {str(e)}")
        except:
            pass
        return jsonify({'error': f'Training failed: {str(e)}', 'traceback': error_tb}), 500


@app.route('/api/results/overview', methods=['GET'])
def get_overview():
    """Return overview dashboard data: KM curves, C-index, SHAP global."""
    try:
        if not state['trained']:
            return jsonify({'error': 'Models not trained yet.'}), 400

        T, E = state['T'], state['E']
        employee_info = state['employee_info']

        # Kaplan-Meier overall curve
        km_overall = kaplan_meier_plot(T, E)

        # Kaplan-Meier by department
        if 'Department' in employee_info.columns:
            departments = employee_info['Department']
            km_department = kaplan_meier_plot(T, E, groups=departments,
                                              group_col_name='Department')
        else:
            km_department = None

        # Global SHAP
        shap_plot = global_shap_plot(state['shap_values'], state['shap_X'])

        # Risk distribution
        preds = state['predictions']
        risk_dist = preds['risk_category'].value_counts().to_dict()
        cluster_dist = preds['resignation_cluster'].value_counts().to_dict()

        # Build response (backward compatible + new fields appended)
        response = {
            'km_overall_plot': km_overall,
            'km_department_plot': km_department,
            'shap_global_plot': shap_plot,
            'model_comparison': state['model_comparison'],
            'risk_distribution': risk_dist,
            'cluster_distribution': cluster_dist,
            'total_employees': len(preds),
            'avg_predicted_tenure': round(float(preds['avg_median_months'].mean()), 1),
        }

        # Append new evaluation fields (frontend ignores but API consumers can use)
        train_result = state.get('train_result')
        if train_result:
            response['split'] = train_result.get('split', {})
            response['cross_validation'] = {
                'cox': train_result['cross_validation']['cox'],
                'rsf': train_result['cross_validation']['rsf'],
            }
            response['hazard_ratios'] = state.get('hazard_ratios', [])
            response['risk_thresholds'] = state.get('risk_thresholds', {})
            response['calibration'] = {
                'cox': train_result['metrics']['cox'].get('calibration', []),
                'rsf': train_result['metrics']['rsf'].get('calibration', []),
            }

        return _jsonify_safe(response)

    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f'Failed to get overview: {str(e)}'}), 500


@app.route('/api/results/employees', methods=['GET'])
def get_employees():
    """Return paginated employee list with predictions."""
    try:
        if not state['trained']:
            return jsonify({'error': 'Models not trained yet.'}), 400

        preds = state['predictions']

        # Search/filter
        search = request.args.get('search', '').strip().lower()
        risk_filter = request.args.get('risk', '').strip()
        cluster_filter = request.args.get('cluster', '').strip()

        filtered = preds.copy()

        if search:
            mask = (
                filtered['EmployeeID'].astype(str).str.contains(search) |
                filtered['Department'].str.lower().str.contains(search, na=False) |
                filtered['JobRole'].str.lower().str.contains(search, na=False)
            )
            filtered = filtered[mask]

        if risk_filter:
            filtered = filtered[filtered['risk_category'] == risk_filter]

        if cluster_filter:
            filtered = filtered[filtered['resignation_cluster'] == cluster_filter]

        # Pagination
        page = int(request.args.get('page', 1))
        per_page = int(request.args.get('per_page', 50))
        total = len(filtered)
        start = (page - 1) * per_page
        end = start + per_page

        page_data = filtered.iloc[start:end]

        # Build response rows (backward compatible)
        rows = []
        for _, row in page_data.iterrows():
            rows.append({
                'employee_id': str(row['EmployeeID']) if pd.notna(row.get('EmployeeID')) else None,
                'age': int(row['Age']) if pd.notna(row.get('Age')) else None,
                'department': str(row.get('Department', 'N/A')),
                'job_role': str(row.get('JobRole', 'N/A')),
                'years_at_company': round(float(row.get('YearsAtCompany', 0)), 1),
                'performance': int(row.get('PerformanceRating', 0)),
                'satisfaction': int(row.get('JobSatisfaction', 0)),
                'overtime': str(row.get('Overtime', 'N/A')),
                'attrition_status': str(row.get('AttritionStatus', 'N/A')),
                'cox_median': round(float(row['cox_median_months']), 1) if not np.isinf(row['cox_median_months']) else 999,
                'rsf_median': round(float(row['rsf_median_months']), 1),
                'avg_median': round(float(row['avg_median_months']), 1),
                'resignation_cluster': row['resignation_cluster'],
                'risk_category': row['risk_category'],
                'duration_months': round(float(row.get('duration_months', 0)), 1),
                'event': int(row.get('event', 0))
            })

        return _jsonify_safe({
            'employees': rows,
            'total': total,
            'page': page,
            'per_page': per_page,
            'total_pages': (total + per_page - 1) // per_page
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f'Failed to get employees: {str(e)}'}), 500


@app.route('/api/results/employee/<string:emp_id>', methods=['GET'])
def get_employee_detail(emp_id):
    """Return detailed prediction for a specific employee."""
    try:
        if not state['trained']:
            return jsonify({'error': 'Models not trained yet.'}), 400

        preds = state['predictions']
        X = state['X']
        cph = state['cph']
        rsf = state['rsf']

        # Find employee
        mask = preds['EmployeeID'].astype(str) == str(emp_id)
        if not mask.any():
            return jsonify({'error': f'Employee {emp_id} not found'}), 404

        idx = mask.idxmax()
        emp_row = preds.loc[idx]
        X_single = X.loc[[idx]]

        # Individual survival curve plot
        surv_plot = plot_employee_survival(cph, rsf, X_single, emp_id)

        # Survival probabilities at key timepoints
        cox_surv = cox_predict_survival(cph, X_single, times=[2, 4, 6, 8, 12, 18, 24])
        surv_probs = {
            f'{int(t)}_months': round(float(cox_surv.loc[t].values[0]), 3)
            for t in cox_surv.index
        }

        # SHAP explanation for this employee
        shap_X = state['shap_X']
        shap_values = state['shap_values']

        # Check if this employee is in the SHAP sample
        if idx in shap_X.index:
            shap_idx = list(shap_X.index).index(idx)
            shap_vals_single = shap_values[shap_idx]
            feature_vals = shap_X.iloc[shap_idx]
        else:
            # Compute SHAP for this specific employee
            explainer = state['shap_explainer']
            shap_vals_single = explainer.shap_values(X_single.values, nsamples=50)[0]
            feature_vals = X_single.iloc[0]

        shap_plot = employee_shap_plot(shap_vals_single, feature_vals, emp_id)
        top_reasons = get_top_reasons(shap_vals_single, feature_vals, top_n=5)

        # Build employee profile (backward compatible)
        profile = {
            'employee_id': str(emp_row['EmployeeID']),
            'age': int(emp_row.get('Age', 0)),
            'gender': str(emp_row.get('Gender', 'N/A')),
            'department': str(emp_row.get('Department', 'N/A')),
            'job_role': str(emp_row.get('JobRole', 'N/A')),
            'salary': round(float(emp_row.get('Salary', 0)), 2),
            'years_at_company': round(float(emp_row.get('YearsAtCompany', 0)), 1),
            'performance_rating': int(emp_row.get('PerformanceRating', 0)),
            'promotion_count': int(emp_row.get('PromotionCount', 0)),
            'work_life_balance': int(emp_row.get('WorkLifeBalance', 0)),
            'overtime': str(emp_row.get('Overtime', 'N/A')),
            'distance_from_home': int(emp_row.get('DistanceFromHome', 0)),
            'training_hours': int(emp_row.get('TrainingHours', 0)),
            'job_satisfaction': int(emp_row.get('JobSatisfaction', 0)),
            'monthly_income': round(float(emp_row.get('MonthlyIncome', 0)), 2),
            'joining_date': str(emp_row.get('JoiningDate', 'N/A')),
            'exit_date': str(emp_row.get('ExitDate', 'N/A')),
            'attrition_status': str(emp_row.get('AttritionStatus', 'N/A')),
            'tenure_months': round(float(emp_row.get('duration_months', 0)), 1),
            'event': int(emp_row.get('event', 0))
        }

        # Prediction dict (backward compatible + new fields appended)
        prediction = {
            'cox_median_months': round(float(emp_row['cox_median_months']), 1) if not np.isinf(emp_row['cox_median_months']) else None,
            'rsf_median_months': round(float(emp_row['rsf_median_months']), 1),
            'avg_median_months': round(float(emp_row['avg_median_months']), 1),
            'resignation_cluster': emp_row['resignation_cluster'],
            'risk_category': emp_row['risk_category'],
            'survival_probabilities': surv_probs
        }

        # NEW: Confidence interval and uncertainty
        uncertainty = compute_prediction_uncertainty(rsf, X_single)
        prediction['confidence_interval'] = {
            'lower': uncertainty['ci_lower'],
            'upper': uncertainty['ci_upper']
        }
        prediction['confidence_score'] = uncertainty['confidence_score']
        prediction['model_source'] = emp_row.get('model_source', 'Weighted Ensemble')
        prediction['data_split'] = emp_row.get('data_split', 'unknown')

        # NEW: Ensemble weights
        ensemble_weights = state.get('ensemble_weights', {'cox': 0.5, 'rsf': 0.5})
        prediction['ensemble_weights'] = ensemble_weights

        # NEW: Test C-index of the model that generated this prediction
        train_result = state.get('train_result', {})
        metrics = train_result.get('metrics', {})
        prediction['model_test_c_index'] = {
            'cox': metrics.get('cox', {}).get('test_c_index'),
            'rsf': metrics.get('rsf', {}).get('test_c_index')
        }

        # Determine stay/leave reasoning (backward compatible)
        if emp_row['risk_category'] in ['Critical', 'High']:
            verdict = 'LIKELY TO LEAVE'
            verdict_detail = (
                f"Employee {emp_id} shows a high resignation risk. "
                f"Predicted median tenure: {prediction['avg_median_months']} months "
                f"(95% CI: {uncertainty['ci_lower']}–{uncertainty['ci_upper']} months). "
                f"Window: {prediction['resignation_cluster']}. "
                f"Model confidence: {uncertainty['confidence_score']}%."
            )
        else:
            verdict = 'LIKELY TO STAY'
            verdict_detail = (
                f"Employee {emp_id} shows low resignation risk. "
                f"Predicted median tenure: {prediction['avg_median_months']} months "
                f"(95% CI: {uncertainty['ci_lower']}–{uncertainty['ci_upper']} months). "
                f"Expected to remain for 12+ months. "
                f"Model confidence: {uncertainty['confidence_score']}%."
            )

        # Generate detailed human-readable explanation
        detailed_explanation = generate_detailed_explanation(
            profile, prediction, top_reasons, surv_probs
        )

        return _jsonify_safe({
            'profile': profile,
            'prediction': prediction,
            'verdict': verdict,
            'verdict_detail': verdict_detail,
            'survival_plot': surv_plot,
            'shap_plot': shap_plot,
            'top_reasons': top_reasons,
            'detailed_explanation': detailed_explanation
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f'Failed to get employee detail: {str(e)}'}), 500


if __name__ == '__main__':
    app.run(debug=True, use_reloader=False, host='0.0.0.0', port=5000)
