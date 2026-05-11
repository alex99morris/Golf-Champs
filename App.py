“””
Golf Champs Team Picker - Flask Web App
Production-ready app for ML-based golf player selection
“””

from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from io import StringIO
import json
import traceback
from datetime import datetime
import pickle
import os

app = Flask(**name**)
app.config[‘MAX_CONTENT_LENGTH’] = 16 * 1024 * 1024  # 16MB max upload

# Global model storage

model_cache = {
‘model’: None,
‘scaler’: None,
‘feature_names’: None,
‘trained’: False
}

class GolfChampsPicker:
“”“ML model for predicting golf tournament performance”””

```
def __init__(self):
    self.model = None
    self.scaler = StandardScaler()
    self.feature_names = [
        'world_rank', 'strokes_gained_tee', 'strokes_gained_approach',
        'strokes_gained_putting', 'driving_accuracy_pct', 'gir_pct',
        'scrambling_pct', 'recent_form'
    ]

def train(self, historical_df):
    """Train model on historical tournament data"""
    try:
        # Prepare data
        df = historical_df[['player_name', 'finish_position'] + self.feature_names].copy()
        df = df.dropna()
        
        if len(df) < 20:
            return False, "Need at least 20 historical records to train"
        
        # Prepare features
        X = df[self.feature_names].copy()
        X['world_rank'] = 1 / (X['world_rank'] + 1)  # Invert rank
        
        # Target
        y = df['finish_position'].values
        
        # Scale
        X_scaled = self.scaler.fit_transform(X)
        
        # Train
        self.model = GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=42,
            verbose=0
        )
        self.model.fit(X_scaled, y)
        
        return True, f"Model trained on {len(df)} records"
    
    except Exception as e:
        return False, f"Training error: {str(e)}"

def predict(self, tournament_field_df):
    """Predict tournament performance"""
    if self.model is None:
        return None, "Model not trained"
    
    try:
        df = tournament_field_df.copy()
        
        # Prepare features
        X = df[self.feature_names].copy()
        X['world_rank'] = 1 / (X['world_rank'] + 1)
        X_scaled = self.scaler.transform(X)
        
        # Predict
        df['predicted_finish'] = self.model.predict(X_scaled)
        df = df.sort_values('predicted_finish').reset_index(drop=True)
        
        return df[['player_name', 'seeded_rank', 'predicted_finish']], None
    
    except Exception as e:
        return None, f"Prediction error: {str(e)}"

def find_teams(self, ranked_df, min_rank_sum=100):
    """Find optimal teams under constraint"""
    try:
        players = ranked_df.to_dict('records')
        valid_teams = []
        
        # Enumerate all 4-player combinations
        from itertools import combinations
        for combo in combinations(players, 4):
            rank_sum = sum(p['seeded_rank'] for p in combo)
            
            if rank_sum >= min_rank_sum:
                team = {
                    'players': [p['player_name'] for p in combo],
                    'seeded_ranks': [int(p['seeded_rank']) for p in combo],
                    'rank_sum': int(rank_sum),
                    'predicted_score': round(sum(p['predicted_finish'] for p in combo), 1),
                    'avg_finish': round(np.mean([p['predicted_finish'] for p in combo]), 1)
                }
                valid_teams.append(team)
        
        if not valid_teams:
            return None, f"No teams found with rank sum >= {min_rank_sum}"
        
        # Sort by predicted score
        valid_teams.sort(key=lambda x: x['predicted_score'])
        
        return valid_teams[:10], None
    
    except Exception as e:
        return None, f"Team selection error: {str(e)}"
```

# Initialize picker

picker = GolfChampsPicker()

@app.route(’/’)
def index():
“”“Main page”””
return render_template(‘index.html’)

@app.route(’/api/train’, methods=[‘POST’])
def train_model():
“”“Train model on historical data”””
try:
if ‘file’ not in request.files:
return jsonify({‘success’: False, ‘message’: ‘No file provided’}), 400

```
    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'message': 'No file selected'}), 400
    
    # Read CSV
    stream = StringIO(file.stream.read().decode('utf-8'))
    df = pd.read_csv(stream)
    
    # Validate columns
    required_cols = ['player_name', 'finish_position', 'world_rank', 'strokes_gained_tee',
                    'strokes_gained_approach', 'strokes_gained_putting', 'driving_accuracy_pct',
                    'gir_pct', 'scrambling_pct', 'recent_form']
    
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        return jsonify({'success': False, 'message': f"Missing columns: {', '.join(missing)}"}), 400
    
    # Train
    success, message = picker.train(df)
    
    if success:
        model_cache['trained'] = True
        return jsonify({'success': True, 'message': message}), 200
    else:
        return jsonify({'success': False, 'message': message}), 400

except Exception as e:
    return jsonify({'success': False, 'message': f"Error: {str(e)}"}), 500
```

@app.route(’/api/predict’, methods=[‘POST’])
def predict_tournament():
“”“Predict rankings for tournament field”””
try:
if not model_cache[‘trained’]:
return jsonify({‘success’: False, ‘message’: ‘Model not trained. Upload historical data first.’}), 400

```
    if 'file' not in request.files:
        return jsonify({'success': False, 'message': 'No file provided'}), 400
    
    file = request.files['file']
    stream = StringIO(file.stream.read().decode('utf-8'))
    df = pd.read_csv(stream)
    
    # Validate columns
    required_cols = ['player_name', 'seeded_rank', 'world_rank', 'strokes_gained_tee',
                    'strokes_gained_approach', 'strokes_gained_putting', 'driving_accuracy_pct',
                    'gir_pct', 'scrambling_pct', 'recent_form']
    
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        return jsonify({'success': False, 'message': f"Missing columns: {', '.join(missing)}"}), 400
    
    # Predict
    ranked, error = picker.predict(df)
    
    if error:
        return jsonify({'success': False, 'message': error}), 400
    
    return jsonify({
        'success': True,
        'rankings': ranked.to_dict('records')
    }), 200

except Exception as e:
    return jsonify({'success': False, 'message': f"Error: {str(e)}"}), 500
```

@app.route(’/api/teams’, methods=[‘POST’])
def get_teams():
“”“Get optimal team recommendations”””
try:
data = request.get_json()

```
    if not data or 'rankings' not in data:
        return jsonify({'success': False, 'message': 'No rankings provided'}), 400
    
    min_rank = data.get('min_rank_sum', 100)
    
    # Convert to DataFrame
    ranked_df = pd.DataFrame(data['rankings'])
    
    # Find teams
    teams, error = picker.find_teams(ranked_df, min_rank)
    
    if error:
        return jsonify({'success': False, 'message': error}), 400
    
    return jsonify({
        'success': True,
        'teams': teams
    }), 200

except Exception as e:
    return jsonify({'success': False, 'message': f"Error: {str(e)}"}), 500
```

@app.route(’/api/status’, methods=[‘GET’])
def status():
“”“Check app status”””
return jsonify({
‘model_trained’: model_cache[‘trained’],
‘timestamp’: datetime.now().isoformat()
}), 200

@app.errorhandler(404)
def not_found(error):
return jsonify({‘success’: False, ‘message’: ‘Not found’}), 404

@app.errorhandler(500)
def server_error(error):
return jsonify({‘success’: False, ‘message’: ‘Server error’}), 500

if **name** == ‘**main**’:
app.run(debug=True, host=‘0.0.0.0’, port=5000)
