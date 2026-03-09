import sys, os
# Add project root to path
project_root = os.path.abspath('c:/Users/srian/Downloads/techoptime/animal_dataset')
sys.path.insert(0, project_root)

from elephant_prediction import config
import pandas as pd

# Load data
df = pd.read_csv(config.DATA_CSV)
# Apply same preprocessing as training to get test set ordering
# For simplicity, assume temporal split used in training script
split_idx = int(0.8 * len(df))
metadata = []
# The training script creates sequences; we just need the individual IDs in order
# We'll extract the individual IDs from the dataframe rows after split
test_df = df.iloc[split_idx:]
# The sample_prediction.png likely uses the first test sample (index 0)
first_id = test_df.iloc[0]['individual-local-identifier']
print('First test sample elephant ID:', first_id)
