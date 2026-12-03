import pandas as pd
from methods.step03_beta import normal_bounds
from files import NORMAL, read, save
if __name__ == '__main__':
    bounds = normal_bounds(read(NORMAL/'03_target_beta.txt'))
    save(pd.DataFrame([{'beta': k, 'minimum': v[0], 'maximum': v[1]} for k,v in bounds.items()]), NORMAL/'04_beta_bounds.txt')
    print(bounds)
