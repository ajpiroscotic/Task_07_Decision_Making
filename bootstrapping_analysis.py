# Compute bootstrap confidence intervals for key performance metrics
import numpy as np
import pandas as pd

np.random.seed(42)

# Load dataset
df = pd.read_csv('data/lacrosse_2023.csv')

# Split 'gp - gs'
gp_gs_split = df['gp - gs'].str.split('-', expand=True)
df['GP'] = gp_gs_split[0].astype(int)
df['GS'] = gp_gs_split[1].astype(int)

# Function to compute bootstrap CI
def bootstrap_ci(data, metric=np.mean, n_boot=1000, ci=95):
    boot_metrics = []
    n = len(data)
    for _ in range(n_boot):
        sample = np.random.choice(data, size=n, replace=True)
        boot_metrics.append(metric(sample))
    lower = np.percentile(boot_metrics, (100-ci)/2)
    upper = np.percentile(boot_metrics, 100-(100-ci)/2)
    return lower, upper

# Bootstrap for goals
goals = df['g'].values
mean_goals = np.mean(goals)
ci_lower, ci_upper = bootstrap_ci(goals)
print(f"Mean Goals: {mean_goals:.2f}, 95% CI: [{ci_lower:.2f}, {ci_upper:.2f}]")

# Bootstrap for assists
assists = df['A'].values
mean_assists = np.mean(assists)
ci_lower_a, ci_upper_a = bootstrap_ci(assists)
print(f"Mean Assists: {mean_assists:.2f}, 95% CI: [{ci_lower_a:.2f}, {ci_upper_a:.2f}]")

# Bootstrap for shooting %
shooting_pct = df['sh%'].dropna().values
mean_shoot = np.mean(shooting_pct)
ci_lower_sh, ci_upper_sh = bootstrap_ci(shooting_pct)
print(f"Mean Shooting %: {mean_shoot:.2f}%, 95% CI: [{ci_lower_sh:.2f}%, {ci_upper_sh:.2f}%]")

# Ground balls correlation with caused turnovers
ground = df['GB'].values
caused = df['ct'].values
corr_values = []
for _ in range(1000):
    idx = np.random.choice(range(len(ground)), len(ground), replace=True)
    corr_values.append(np.corrcoef(ground[idx], caused[idx])[0,1])
mean_corr = np.mean(corr_values)
ci_lower_corr = np.percentile(corr_values, 2.5)
ci_upper_corr = np.percentile(corr_values, 97.5)
print(f"Correlation GB vs Caused Turnovers: {mean_corr:.2f}, 95% CI: [{ci_lower_corr:.2f}, {ci_upper_corr:.2f}]")
