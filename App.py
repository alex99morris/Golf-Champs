"""
Golf Champs - Sports Betting Dashboard
Flask Web App with ML-based predictions and betting analytics
"""

from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from io import StringIO
import json
from datetime import datetime
import uuid

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# Global model storage
model_cache = {
    'model': None,
    'scaler': None,
    'feature_names': None,
    'trained': False
}

# In-memory bet storage
bets_store = []
bankroll_store = {'initial': 1000.0, 'current': 1000.0, 'unit_size': 10.0}


class GolfChampsPicker:
    """ML model for predicting golf tournament performance"""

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
            df = historical_df[['player_name', 'finish_position'] + self.feature_names].copy()
            df = df.dropna()

            if len(df) < 20:
                return False, "Need at least 20 historical records to train"

            X = df[self.feature_names].copy()
            X['world_rank'] = 1 / (X['world_rank'] + 1)
            y = df['finish_position'].values
            X_scaled = self.scaler.fit_transform(X)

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
            X = df[self.feature_names].copy()
            X['world_rank'] = 1 / (X['world_rank'] + 1)
            X_scaled = self.scaler.transform(X)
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

            valid_teams.sort(key=lambda x: x['predicted_score'])
            return valid_teams[:10], None

        except Exception as e:
            return None, f"Team selection error: {str(e)}"


picker = GolfChampsPicker()


@app.route('/')
def index():
    """Main dashboard"""
    return render_template('dashboard.html')


@app.route('/picker')
def picker_page():
    """Original team picker page"""
    return render_template('index.html')


# --- Betting Dashboard API ---

@app.route('/api/bankroll', methods=['GET'])
def get_bankroll():
    """Get current bankroll status"""
    settled = [b for b in bets_store if b['status'] != 'pending']
    pending = [b for b in bets_store if b['status'] == 'pending']

    total_staked = sum(b['stake'] for b in bets_store)
    total_returns = sum(b.get('returns', 0) for b in settled)
    total_profit = total_returns - sum(b['stake'] for b in settled)

    wins = len([b for b in settled if b['status'] == 'won'])
    losses = len([b for b in settled if b['status'] == 'lost'])

    win_rate = (wins / len(settled) * 100) if settled else 0
    roi = (total_profit / sum(b['stake'] for b in settled) * 100) if settled else 0

    return jsonify({
        'success': True,
        'bankroll': {
            'initial': bankroll_store['initial'],
            'current': bankroll_store['current'],
            'unit_size': bankroll_store['unit_size'],
            'total_staked': round(total_staked, 2),
            'total_returns': round(total_returns, 2),
            'total_profit': round(total_profit, 2),
            'pending_bets': len(pending),
            'settled_bets': len(settled),
            'wins': wins,
            'losses': losses,
            'win_rate': round(win_rate, 1),
            'roi': round(roi, 1)
        }
    }), 200


@app.route('/api/bankroll/settings', methods=['POST'])
def update_bankroll():
    """Update bankroll settings"""
    data = request.get_json()
    if not data:
        return jsonify({'success': False, 'message': 'No data provided'}), 400

    if 'initial' in data:
        bankroll_store['initial'] = float(data['initial'])
    if 'current' in data:
        bankroll_store['current'] = float(data['current'])
    if 'unit_size' in data:
        bankroll_store['unit_size'] = float(data['unit_size'])

    return jsonify({'success': True, 'bankroll': bankroll_store}), 200


@app.route('/api/bets', methods=['GET'])
def get_bets():
    """Get all bets with optional filtering"""
    status_filter = request.args.get('status')
    sport_filter = request.args.get('sport')

    filtered = bets_store.copy()
    if status_filter:
        filtered = [b for b in filtered if b['status'] == status_filter]
    if sport_filter:
        filtered = [b for b in filtered if b['sport'] == sport_filter]

    filtered.sort(key=lambda x: x['created_at'], reverse=True)
    return jsonify({'success': True, 'bets': filtered}), 200


@app.route('/api/bets', methods=['POST'])
def place_bet():
    """Record a new bet"""
    data = request.get_json()
    if not data:
        return jsonify({'success': False, 'message': 'No data provided'}), 400

    required = ['sport', 'event', 'selection', 'odds', 'stake']
    missing = [f for f in required if f not in data]
    if missing:
        return jsonify({'success': False, 'message': f"Missing fields: {', '.join(missing)}"}), 400

    odds = float(data['odds'])
    stake = float(data['stake'])

    if stake <= 0:
        return jsonify({'success': False, 'message': 'Stake must be positive'}), 400
    if odds <= 1.0:
        return jsonify({'success': False, 'message': 'Odds must be greater than 1.0'}), 400

    bet = {
        'id': str(uuid.uuid4())[:8],
        'sport': data['sport'],
        'event': data['event'],
        'selection': data['selection'],
        'bet_type': data.get('bet_type', 'single'),
        'odds': odds,
        'stake': stake,
        'potential_returns': round(odds * stake, 2),
        'status': 'pending',
        'returns': 0,
        'profit': 0,
        'notes': data.get('notes', ''),
        'created_at': datetime.now().isoformat(),
        'settled_at': None
    }

    bets_store.append(bet)
    bankroll_store['current'] -= stake

    return jsonify({'success': True, 'bet': bet}), 201


@app.route('/api/bets/<bet_id>/settle', methods=['POST'])
def settle_bet(bet_id):
    """Settle a bet as won or lost"""
    data = request.get_json()
    if not data or 'result' not in data:
        return jsonify({'success': False, 'message': 'Result required (won/lost/void)'}), 400

    result = data['result']
    if result not in ('won', 'lost', 'void'):
        return jsonify({'success': False, 'message': 'Result must be won, lost, or void'}), 400

    bet = next((b for b in bets_store if b['id'] == bet_id), None)
    if not bet:
        return jsonify({'success': False, 'message': 'Bet not found'}), 404

    if bet['status'] != 'pending':
        return jsonify({'success': False, 'message': 'Bet already settled'}), 400

    bet['status'] = result
    bet['settled_at'] = datetime.now().isoformat()

    if result == 'won':
        bet['returns'] = bet['potential_returns']
        bet['profit'] = bet['returns'] - bet['stake']
        bankroll_store['current'] += bet['returns']
    elif result == 'void':
        bet['returns'] = bet['stake']
        bet['profit'] = 0
        bankroll_store['current'] += bet['stake']
    else:
        bet['returns'] = 0
        bet['profit'] = -bet['stake']

    return jsonify({'success': True, 'bet': bet}), 200


@app.route('/api/bets/<bet_id>', methods=['DELETE'])
def delete_bet(bet_id):
    """Delete a pending bet"""
    global bets_store
    bet = next((b for b in bets_store if b['id'] == bet_id), None)
    if not bet:
        return jsonify({'success': False, 'message': 'Bet not found'}), 404

    if bet['status'] == 'pending':
        bankroll_store['current'] += bet['stake']

    bets_store = [b for b in bets_store if b['id'] != bet_id]
    return jsonify({'success': True}), 200


@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Get betting statistics and analytics"""
    if not bets_store:
        return jsonify({'success': True, 'stats': {
            'by_sport': {},
            'by_month': {},
            'streak': 0,
            'best_bet': None,
            'worst_bet': None,
            'avg_odds': 0
        }}), 200

    settled = [b for b in bets_store if b['status'] != 'pending']

    # Stats by sport
    by_sport = {}
    for bet in settled:
        sport = bet['sport']
        if sport not in by_sport:
            by_sport[sport] = {'bets': 0, 'wins': 0, 'profit': 0, 'staked': 0}
        by_sport[sport]['bets'] += 1
        by_sport[sport]['staked'] += bet['stake']
        by_sport[sport]['profit'] += bet['profit']
        if bet['status'] == 'won':
            by_sport[sport]['wins'] += 1

    for sport in by_sport:
        s = by_sport[sport]
        s['win_rate'] = round(s['wins'] / s['bets'] * 100, 1) if s['bets'] else 0
        s['roi'] = round(s['profit'] / s['staked'] * 100, 1) if s['staked'] else 0
        s['profit'] = round(s['profit'], 2)
        s['staked'] = round(s['staked'], 2)

    # Current streak
    streak = 0
    if settled:
        sorted_settled = sorted(settled, key=lambda x: x['settled_at'] or '', reverse=True)
        last_result = sorted_settled[0]['status']
        for b in sorted_settled:
            if b['status'] == last_result:
                streak += 1
            else:
                break
        if last_result == 'lost':
            streak = -streak

    # Best/worst bets
    best = max(settled, key=lambda x: x['profit']) if settled else None
    worst = min(settled, key=lambda x: x['profit']) if settled else None

    avg_odds = np.mean([b['odds'] for b in bets_store]) if bets_store else 0

    return jsonify({
        'success': True,
        'stats': {
            'by_sport': by_sport,
            'streak': streak,
            'best_bet': best,
            'worst_bet': worst,
            'avg_odds': round(avg_odds, 2),
            'total_bets': len(bets_store)
        }
    }), 200


@app.route('/api/value', methods=['POST'])
def calculate_value():
    """Calculate expected value for a potential bet"""
    data = request.get_json()
    if not data:
        return jsonify({'success': False, 'message': 'No data provided'}), 400

    odds = float(data.get('odds', 0))
    probability = float(data.get('probability', 0))

    if odds <= 1.0 or probability <= 0 or probability > 100:
        return jsonify({'success': False, 'message': 'Invalid odds or probability'}), 400

    prob_decimal = probability / 100
    implied_prob = 1 / odds * 100
    ev = (prob_decimal * (odds - 1)) - (1 - prob_decimal)
    kelly = ((odds - 1) * prob_decimal - (1 - prob_decimal)) / (odds - 1) if odds > 1 else 0

    return jsonify({
        'success': True,
        'analysis': {
            'decimal_odds': odds,
            'implied_probability': round(implied_prob, 1),
            'your_probability': probability,
            'edge': round(probability - implied_prob, 1),
            'expected_value': round(ev * 100, 1),
            'kelly_fraction': round(max(0, kelly) * 100, 2),
            'recommended_stake': round(max(0, kelly) * bankroll_store['current'], 2),
            'is_value': probability > implied_prob
        }
    }), 200


# --- Original Team Picker API (preserved) ---

@app.route('/api/train', methods=['POST'])
def train_model():
    """Train model on historical data"""
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'message': 'No file provided'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'success': False, 'message': 'No file selected'}), 400

        stream = StringIO(file.stream.read().decode('utf-8'))
        df = pd.read_csv(stream)

        required_cols = ['player_name', 'finish_position', 'world_rank', 'strokes_gained_tee',
                         'strokes_gained_approach', 'strokes_gained_putting', 'driving_accuracy_pct',
                         'gir_pct', 'scrambling_pct', 'recent_form']

        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            return jsonify({'success': False, 'message': f"Missing columns: {', '.join(missing)}"}), 400

        success, message = picker.train(df)

        if success:
            model_cache['trained'] = True
            return jsonify({'success': True, 'message': message}), 200
        else:
            return jsonify({'success': False, 'message': message}), 400

    except Exception as e:
        return jsonify({'success': False, 'message': f"Error: {str(e)}"}), 500


@app.route('/api/predict', methods=['POST'])
def predict_tournament():
    """Predict rankings for tournament field"""
    try:
        if not model_cache['trained']:
            return jsonify({'success': False, 'message': 'Model not trained. Upload historical data first.'}), 400

        if 'file' not in request.files:
            return jsonify({'success': False, 'message': 'No file provided'}), 400

        file = request.files['file']
        stream = StringIO(file.stream.read().decode('utf-8'))
        df = pd.read_csv(stream)

        required_cols = ['player_name', 'seeded_rank', 'world_rank', 'strokes_gained_tee',
                         'strokes_gained_approach', 'strokes_gained_putting', 'driving_accuracy_pct',
                         'gir_pct', 'scrambling_pct', 'recent_form']

        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            return jsonify({'success': False, 'message': f"Missing columns: {', '.join(missing)}"}), 400

        ranked, error = picker.predict(df)

        if error:
            return jsonify({'success': False, 'message': error}), 400

        return jsonify({
            'success': True,
            'rankings': ranked.to_dict('records')
        }), 200

    except Exception as e:
        return jsonify({'success': False, 'message': f"Error: {str(e)}"}), 500


@app.route('/api/teams', methods=['POST'])
def get_teams():
    """Get optimal team recommendations"""
    try:
        data = request.get_json()

        if not data or 'rankings' not in data:
            return jsonify({'success': False, 'message': 'No rankings provided'}), 400

        min_rank = data.get('min_rank_sum', 100)
        ranked_df = pd.DataFrame(data['rankings'])
        teams, error = picker.find_teams(ranked_df, min_rank)

        if error:
            return jsonify({'success': False, 'message': error}), 400

        return jsonify({
            'success': True,
            'teams': teams
        }), 200

    except Exception as e:
        return jsonify({'success': False, 'message': f"Error: {str(e)}"}), 500


@app.route('/api/status', methods=['GET'])
def status():
    """Check app status"""
    return jsonify({
        'model_trained': model_cache['trained'],
        'timestamp': datetime.now().isoformat()
    }), 200


@app.errorhandler(404)
def not_found(error):
    return jsonify({'success': False, 'message': 'Not found'}), 404


@app.errorhandler(500)
def server_error(error):
    return jsonify({'success': False, 'message': 'Server error'}), 500


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
