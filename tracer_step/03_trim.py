from methods.step02_trim import trim
from files import NORMAL, ATTACK, read, save
if __name__ == '__main__':
    for folder, names in [(NORMAL, ['target', 'leader']), (ATTACK, ['target'])]:
        for name in names:
            save(trim(read(folder/f'01_{name}_raw.txt')), folder/f'02_{name}_trimmed.txt')
    print('Trimmed trajectories saved; original Time retained.')
