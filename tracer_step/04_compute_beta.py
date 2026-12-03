from methods.step03_beta import compute
from files import NORMAL, ATTACK, read, save
if __name__ == '__main__':
    for folder in [NORMAL, ATTACK]:
        save(compute(read(folder/'02_target_trimmed.txt')), folder/'03_target_beta.txt')
    print('Three beta columns saved.')
