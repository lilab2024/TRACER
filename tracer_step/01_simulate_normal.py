from methods.step01_simulate import simulate
from files import NORMAL, save
if __name__ == '__main__':
    target, leader = simulate('normal')
    save(target, NORMAL/'01_target_raw.txt')
    save(leader, NORMAL/'01_leader_raw.txt')
    print('Normal target and leader saved.')
