import pandas as pd
import torch
from methods import step05_repair_core as core
from files import NORMAL, ATTACK, read, save
from settings import EPOCHS, TORCH_THREADS
if __name__ == '__main__':
    torch.set_num_threads(TORCH_THREADS)
    core.GAIL_EPOCHS = EPOCHS
    expert, abnormal = read(ATTACK/'05_training.txt'), read(ATTACK/'05_abnormal.txt')
    leader = read(NORMAL/'02_leader_trimmed.txt').Speed_Leader.values
    columns = ['Spacing', 'Speed_Follower', 'Relative_speed']
    for run in range(1,6):
        if abnormal.empty:
            repaired = pd.DataFrame(columns=['Time','Repaired_Spacing','Repaired_Speed','Repaired_Relative_speed'])
        else:
            model = core.HGAIL()
            model.train_gailpair(expert[columns].values, expert[['Speed_Follower']].values)
            states, _ = core.repair_trajectory(model, abnormal[columns].values, leader)
            repaired = pd.DataFrame(states, columns=['Repaired_Spacing','Repaired_Speed','Repaired_Relative_speed'])
            repaired.insert(0,'Time', abnormal.Time.to_numpy())
            torch.save(model.policy.state_dict(), ATTACK/f'06_policy_run_{run:02d}.pt')
        save(repaired, ATTACK/f'06_repaired_run_{run:02d}.txt')
        print('Saved repair', run)
