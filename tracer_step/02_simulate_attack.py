from methods.step01_simulate import simulate
from files import ATTACK, save
from settings import SCENARIO
if __name__ == '__main__':
    target, _ = simulate(SCENARIO)
    save(target, ATTACK/'01_target_raw.txt')
    print(SCENARIO, 'target saved.')
