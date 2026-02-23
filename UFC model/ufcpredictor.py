import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from datetime import datetime

df = pd.read_csv('ufc-master.csv').copy()

df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date')
df['red_win'] = (df['Winner'] == 'Red').astype('int')

finish_mapping = {
    'U-DEC': 'Decision', 'S-DEC': 'Decision', 'M-DEC': 'Decision',
    'KO/TKO': 'KO/TKO', 'KO': 'KO/TKO', 'TKO': 'KO/TKO',
    'SUB': 'Submission', 'Technical Submission': 'Submission'
}
df['Finish'] = df['Finish'].map(finish_mapping).fillna('Other')

df['outcome_type'] = df.apply(lambda row:
                              'Red_' + row['Finish'] if row['Winner'] == 'Red'
                              else 'Blue_' + row['Finish'] if row['Winner'] == 'Blue'
                              else 'Unknown', axis=1)

# physical differences
df['height_diff'] = df['RedHeightCms'] - df['BlueHeightCms']
df['reach_diff'] = df['RedReachCms'] - df['BlueReachCms']
df['age_diff'] = df['RedAge'] - df['BlueAge']
df['weight_diff'] = df['RedWeightLbs'] - df['BlueWeightLbs']

# win loss ratios
df['red_win_ratio'] = df['RedWins'] / (df['RedWins'] + df['RedLosses']).replace(0, 1)
df['blue_win_ratio'] = df['BlueWins'] / (df['BlueWins'] + df['BlueLosses']).replace(0, 1)
df['win_ratio_diff'] = df['red_win_ratio'] - df['blue_win_ratio']

df['red_defense'] = 1 - (df['RedLosses'] / (df['RedLosses'] + df['RedWins'])).replace(np.nan, 0.5)
df['blue_defense'] = 1 - (df['BlueLosses'] / (df['BlueLosses'] + df['BlueWins'])).replace(np.nan, 0.5)

df['red_experience'] = df['RedTotalRoundsFought']
df['blue_experience'] = df['BlueTotalRoundsFought']
df['experience_diff'] = df['red_experience'] - df['blue_experience']

current_year = datetime.now().year
df['red_recent_activity'] = df['RedTotalRoundsFought'] / (current_year - df['Date'].dt.year + 1)
df['blue_recent_activity'] = df['BlueTotalRoundsFought'] / (current_year - df['Date'].dt.year + 1)

#stance matchups
def get_stance_matchup(red_stance, blue_stance):
    if pd.isna(red_stance) or pd.isna(blue_stance):
        return 'unknown'
    if red_stance == blue_stance:
        return 'same'
    elif {'Orthodox', 'Southpaw'} == {red_stance, blue_stance}:
        return 'orthodox_vs_south'
    else:
        return 'other'

df['stance_matchup'] = df.apply(
    lambda row: get_stance_matchup(row['RedStance'], row['BlueStance']), axis=1
)

#finish Rates
for color in ['Red', 'Blue']:

    ko_wins = df.get(f'{color}WinsByKO', pd.Series(0, index=df.index)) + df.get(f'{color}WinsByTKODoctorStoppage',
                                                                                pd.Series(0, index=df.index))
    df[f'{color.lower()}_ko_rate'] = ko_wins / df[f'{color}Wins'].replace(0, 1)

    sub_wins = df.get(f'{color}WinsBySubmission', pd.Series(0, index=df.index))
    df[f'{color.lower()}_sub_rate'] = sub_wins / df[f'{color}Wins'].replace(0, 1)

    dec_wins = (
            df.get(f'{color}WinsByDecisionUnanimous', pd.Series(0, index=df.index)) +
            df.get(f'{color}WinsByDecisionSplit', pd.Series(0, index=df.index)) +
            df.get(f'{color}WinsByDecisionMajority', pd.Series(0, index=df.index))
    )
    df[f'{color.lower()}_dec_rate'] = dec_wins / df[f'{color}Wins'].replace(0, 1)

# feature Selection
features = [
    # physical differences
    'height_diff', 'reach_diff', 'age_diff', 'weight_diff',

    # PI
    'win_ratio_diff',
    'red_ko_rate', 'blue_ko_rate',
    'red_sub_rate', 'blue_sub_rate',
    'red_dec_rate', 'blue_dec_rate',
    'red_defense', 'blue_defense',
    'experience_diff',
    'red_recent_activity', 'blue_recent_activity',

    'RedAvgSigStrPct', 'BlueAvgSigStrPct',
    'RedAvgTDPct', 'BlueAvgTDPct',
    'RedAvgSubAtt', 'BlueAvgSubAtt',

    'stance_matchup', 'WeightClass'
]

# data prep
X = df[features].copy()
y_winner = df['red_win']  # For winner prediction

numeric_cols = X.select_dtypes(include=[np.number]).columns
for col in numeric_cols:
    if col in X.columns:
        X[col] = X[col].fillna(X[col].median())

categorical_cols = ['stance_matchup', 'WeightClass']
for col in categorical_cols:
    if col in X.columns:
        mode_val = X[col].mode()
        if len(mode_val) > 0:
            X[col] = X[col].fillna(mode_val[0])
        else:
            X[col] = X[col].fillna('unknown')

numeric_features = [f for f in features if f not in ['stance_matchup', 'WeightClass']]
categorical_features = [f for f in ['stance_matchup', 'WeightClass'] if f in features]

stance_categories = X['stance_matchup'].unique().tolist() if 'stance_matchup' in X.columns else ['unknown']
weight_categories = X['WeightClass'].unique().tolist() if 'WeightClass' in X.columns else ['Unknown']

numeric_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('onehot', OneHotEncoder(
        categories=[stance_categories, weight_categories],
        handle_unknown='ignore',
        sparse_output=False
    ))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# split data
X_train, X_test, y_winner_train, y_winner_test = train_test_split(
    X, y_winner, test_size=0.2, random_state=42
)

# model -=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=
winner_model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000, class_weight='balanced'))
])
winner_model.fit(X_train, y_winner_train)

X_train_transformed = winner_model.named_steps['preprocessor'].transform(X_train)
print(f"Features after preprocessing: {X_train_transformed.shape[1]}")

# method prediction
method_df = df[df['outcome_type'].isin(['Red_Decision', 'Red_KO/TKO', 'Red_Submission',
                                        'Blue_Decision', 'Blue_KO/TKO', 'Blue_Submission'])].copy()

if not method_df.empty and len(method_df['outcome_type'].unique()) >= 3:
    print(f"Method model training data: {len(method_df)} fights")
    print(f"Method distribution: {method_df['outcome_type'].value_counts().to_dict()}")

    X_method = method_df[features].copy()
    y_method = method_df['outcome_type']

    # Apply same preprocessing to method data
    for col in numeric_cols:
        if col in X_method.columns:
            X_method[col] = X_method[col].fillna(X_method[col].median())

    for col in categorical_cols:
        if col in X_method.columns:
            mode_val = X_method[col].mode()
            if len(mode_val) > 0:
                X_method[col] = X_method[col].fillna(mode_val[0])
            else:
                X_method[col] = X_method[col].fillna('unknown')

    if len(X_method) > 100:  # Require at least 100 fights
        X_method_train, X_method_test, y_method_train, y_method_test = train_test_split(
            X_method, y_method, test_size=0.2, random_state=42, stratify=y_method
        )

        method_model = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', RandomForestClassifier(
                n_estimators=200,
                class_weight='balanced',
                random_state=42,
                max_depth=10,
                min_samples_split=5
            ))
        ])
        method_model.fit(X_method_train, y_method_train)

        # Test the method model
        method_score = method_model.score(X_method_test, y_method_test)
        print(f"Method prediction accuracy: {method_score:.3f}")
    else:
        method_model = None
        print(f"Warning: Not enough data for method prediction (only {len(X_method)} fights)")
else:
    method_model = None
    print("Warning: Not enough data for method prediction model")

fighter_stats = []

for _, row in df.iterrows():
    # red stats
    red_stats = {
        'name': row['RedFighter'],
        'date': row['Date'],
        'height': row['RedHeightCms'],
        'reach': row['RedReachCms'],
        'age': row['RedAge'],
        'weight': row['RedWeightLbs'],
        'wins': row['RedWins'],
        'losses': row['RedLosses'],
        'ko_wins': row.get('RedWinsByKO', 0) + row.get('RedWinsByTKODoctorStoppage', 0),
        'sub_wins': row.get('RedWinsBySubmission', 0),
        'dec_wins': row.get('RedWinsByDecisionUnanimous', 0) +
                    row.get('RedWinsByDecisionSplit', 0) +
                    row.get('RedWinsByDecisionMajority', 0),
        'stance': row['RedStance'],
        'weight_class': row['WeightClass'],
        'total_rounds': row['RedTotalRoundsFought'],
        'sig_str_pct': row['RedAvgSigStrPct'],
        'td_pct': row['RedAvgTDPct'],
        'sub_att': row['RedAvgSubAtt']
    }
    fighter_stats.append(red_stats)

    # blue stats
    blue_stats = {
        'name': row['BlueFighter'],
        'date': row['Date'],
        'height': row['BlueHeightCms'],
        'reach': row['BlueReachCms'],
        'age': row['BlueAge'],
        'weight': row['BlueWeightLbs'],
        'wins': row['BlueWins'],
        'losses': row['BlueLosses'],
        'ko_wins': row.get('BlueWinsByKO', 0) + row.get('BlueWinsByTKODoctorStoppage', 0),
        'sub_wins': row.get('BlueWinsBySubmission', 0),
        'dec_wins': row.get('BlueWinsByDecisionUnanimous', 0) +
                    row.get('BlueWinsByDecisionSplit', 0) +
                    row.get('BlueWinsByDecisionMajority', 0),
        'stance': row['BlueStance'],
        'weight_class': row['WeightClass'],
        'total_rounds': row['BlueTotalRoundsFought'],
        'sig_str_pct': row['BlueAvgSigStrPct'],
        'td_pct': row['BlueAvgTDPct'],
        'sub_att': row['BlueAvgSubAtt']
    }
    fighter_stats.append(blue_stats)

fighter_df = pd.DataFrame(fighter_stats)
fighter_df = fighter_df.sort_values('date').groupby('name').last()

# find fighter name in function
def find_fighter_name(search_name):
    search_name_lower = search_name.lower()

    # exact match
    for fighter in fighter_df.index:
        if fighter.lower() == search_name_lower:
            return fighter

    # partial match
    matches = []
    for fighter in fighter_df.index:
        if search_name_lower in fighter.lower() or fighter.lower() in search_name_lower:
            matches.append(fighter)

    if len(matches) == 1:
        return matches[0]
    elif len(matches) > 1:
        print(f"Multiple matches found for '{search_name}': {matches}")
        return matches[0]  # Return first match

    return None

def predict_fight(red_name, blue_name):
    red_exact = find_fighter_name(red_name)
    blue_exact = find_fighter_name(blue_name)

    if not red_exact:
        print(f"Fighter '{red_name}' not found. Similar fighters:")
        similar = [f for f in fighter_df.index if any(word in f.lower() for word in red_name.lower().split())][:5]
        print(similar)
        return None

    if not blue_exact:
        print(f"Fighter '{blue_name}' not found. Similar fighters:")
        similar = [f for f in fighter_df.index if any(word in f.lower() for word in blue_name.lower().split())][:5]
        print(similar)
        return None

    try:
        red_stats = fighter_df.loc[red_exact]
        blue_stats = fighter_df.loc[blue_exact]
    except KeyError as e:
        missing = str(e).strip("'")
        return f"Error: Fighter '{missing}' not found in database"

    # calc win ratios
    red_total_fights = red_stats['wins'] + red_stats['losses']
    blue_total_fights = blue_stats['wins'] + blue_stats['losses']

    red_win_ratio = red_stats['wins'] / red_total_fights if red_total_fights > 0 else 0.5
    blue_win_ratio = blue_stats['wins'] / blue_total_fights if blue_total_fights > 0 else 0.5

    def safe_div(num, den):
        return num / den if den != 0 else 0

    fight_features = {
        'height_diff': (red_stats.get('height', 0) or 0) - (blue_stats.get('height', 0) or 0),
        'reach_diff': (red_stats.get('reach', 0) or 0) - (blue_stats.get('reach', 0) or 0),
        'age_diff': (red_stats.get('age', 0) or 0) - (blue_stats.get('age', 0) or 0),
        'weight_diff': (red_stats.get('weight', 0) or 0) - (blue_stats.get('weight', 0) or 0),

        'win_ratio_diff': red_win_ratio - blue_win_ratio,
        'red_ko_rate': safe_div(red_stats.get('ko_wins', 0), red_stats.get('wins', 1)),
        'blue_ko_rate': safe_div(blue_stats.get('ko_wins', 0), blue_stats.get('wins', 1)),
        'red_sub_rate': safe_div(red_stats.get('sub_wins', 0), red_stats.get('wins', 1)),
        'blue_sub_rate': safe_div(blue_stats.get('sub_wins', 0), blue_stats.get('wins', 1)),
        'red_dec_rate': safe_div(red_stats.get('dec_wins', 0), red_stats.get('wins', 1)),
        'blue_dec_rate': safe_div(blue_stats.get('dec_wins', 0), blue_stats.get('wins', 1)),
        'red_defense': 1 - safe_div(red_stats.get('losses', 0), red_total_fights) if red_total_fights > 0 else 0.5,
        'blue_defense': 1 - safe_div(blue_stats.get('losses', 0), blue_total_fights) if blue_total_fights > 0 else 0.5,
        'experience_diff': (red_stats.get('total_rounds', 0) or 0) - (blue_stats.get('total_rounds', 0) or 0),
        'red_recent_activity': safe_div(red_stats.get('total_rounds', 0) or 0,
                                        datetime.now().year - red_stats['date'].year + 1),
        'blue_recent_activity': safe_div(blue_stats.get('total_rounds', 0) or 0,
                                         datetime.now().year - blue_stats['date'].year + 1),

        'RedAvgSigStrPct': red_stats.get('sig_str_pct') if pd.notna(red_stats.get('sig_str_pct')) else 0,
        'BlueAvgSigStrPct': blue_stats.get('sig_str_pct') if pd.notna(blue_stats.get('sig_str_pct')) else 0,
        'RedAvgTDPct': red_stats.get('td_pct') if pd.notna(red_stats.get('td_pct')) else 0,
        'BlueAvgTDPct': blue_stats.get('td_pct') if pd.notna(blue_stats.get('td_pct')) else 0,
        'RedAvgSubAtt': red_stats.get('sub_att') if pd.notna(red_stats.get('sub_att')) else 0,
        'BlueAvgSubAtt': blue_stats.get('sub_att') if pd.notna(blue_stats.get('sub_att')) else 0,

        'stance_matchup': get_stance_matchup(red_stats.get('stance'), blue_stats.get('stance')),
        'WeightClass': red_stats.get('weight_class') or blue_stats.get('weight_class') or 'Unknown'
    }

    input_df = pd.DataFrame([fight_features], columns=features)
    for col in numeric_cols:
        if col in input_df.columns and pd.isna(input_df[col].iloc[0]):
            input_df[col] = input_df[col].fillna(0)

    for col in categorical_cols:
        if col in input_df.columns and pd.isna(input_df[col].iloc[0]):
            input_df[col] = input_df[col].fillna('unknown')

    if 'stance_matchup' in input_df.columns:
        if input_df['stance_matchup'].iloc[0] not in stance_categories:
            input_df['stance_matchup'] = 'unknown'

    if 'WeightClass' in input_df.columns:
        if input_df['WeightClass'].iloc[0] not in weight_categories:
            input_df['WeightClass'] = weight_categories[0] if weight_categories else 'Unknown'

    # predict winner
    try:
        winner_proba = winner_model.predict_proba(input_df)[0]
        red_win_prob = winner_proba[1]
        blue_win_prob = winner_proba[0]

        if red_win_prob > blue_win_prob:
            overall_winner = red_exact
            overall_confidence = red_win_prob * 100
        else:
            overall_winner = blue_exact
            overall_confidence = blue_win_prob * 100

        method_predictions = {}
        if method_model is not None:
            try:
                method_proba = method_model.predict_proba(input_df)[0]
                method_classes = method_model.classes_

                for i, method_class in enumerate(method_classes):
                    prob = method_proba[i]

                    if '_' in method_class:
                        color, method = method_class.split('_', 1)
                        fighter_name = red_exact if color == 'Red' else blue_exact
                        method_predictions[f"{fighter_name} by {method}"] = prob * 100

                method_predictions = dict(sorted(method_predictions.items(),
                                                 key=lambda x: x[1], reverse=True))

            except Exception as e:
                print(f"Method prediction failed: {e}")
                method_predictions = {}

        print(f" WINNER: {overall_winner} ({overall_confidence:.1f}% confidence)")

        if method_predictions:
            print(f" METHOD OF VICTORY")

            for method, prob in method_predictions.items():
                print(f"{method}: {prob:.1f}%")

        else:
            print(f" BASIC BREAKDOWN:")
            print(f"{red_exact}: {red_win_prob:.1%}")
            print(f"{blue_exact}: {blue_win_prob:.1%}")

        return {
            'overall_winner': overall_winner,
            'overall_confidence': overall_confidence,
            'red_fighter': red_exact,
            'blue_fighter': blue_exact,
            'red_win_prob': red_win_prob,
            'blue_win_prob': blue_win_prob,
            'method_predictions': method_predictions
        }
    except Exception as e:
        print(f"error during prediction: {e}")
        print(f"expected features: {len(features)}")
        return None


def search_fighters(partial_name):
    matches = []
    partial_lower = partial_name.lower()

    for fighter in fighter_df.index:
        if partial_lower in fighter.lower():
            matches.append(fighter)

    return sorted(matches)

if __name__ == "__main__":
    # ========================================
    #  CHANGE FIGHTERS HERE
    # ========================================
    fighter1 = 'Khamzat Chimaev'
    fighter2 = 'Dricus du plessis'

    print(f"\n  {fighter1.title()} vs {fighter2.title()}")
    result = predict_fight(fighter1, fighter2)
