from methods.step04_label import label, split_training
from files import NORMAL, ATTACK, read, save
if __name__ == '__main__':
    table = read(NORMAL/'04_beta_bounds.txt')
    bounds = {row.beta: [row.minimum, row.maximum] for row in table.itertuples()}
    labeled = label(read(ATTACK/'03_target_beta.txt'), bounds)
    expert, abnormal = split_training(labeled)
    save(labeled, ATTACK/'04_target_labeled.txt')
    save(expert, ATTACK/'05_training.txt')
    save(abnormal, ATTACK/'05_abnormal.txt')
    print('Training rows:', len(expert), 'Abnormal rows:', len(abnormal))
