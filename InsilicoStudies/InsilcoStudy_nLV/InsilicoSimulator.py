import numpy as np
import pandas as pd
import GPy
from matplotlib import pyplot as plt
from methods.DataPrep import dataprep
from methods.GetKernel import Scaling_data, get_kernel

def data_generation(X_test):

    initN = 23
    Nc = 2
    C_list = [3, 19]  #
    assert Nc == len(C_list)
    Nx = 3
    nDim = Nc + Nx
    Niter = 1
    batch_size = 11
    bounds = [{'name': 'Carbon_Type', 'type': 'categorical', 'domain': np.arange(0, 19)},  # Carbon Source type
              {'name': 'Conc_Carbon', 'type': 'continuous', 'domain': (0, 1)},
              {'name': 'Gly_OG', 'type': 'continuous', 'domain': (0, 1)},
              {'name': 'Met_Prod', 'type': 'continuous', 'domain': (0, 1)}]

    # 0 - lb and 1 - ub
    data_param = {'C': C_list, 'Nc': Nc, 'Nx': Nx, 'nDim': Nc + Nx, 'bounds': bounds, 'approach_type': 'CoCa',
                  'prob_type': 'UnConstrained', 'initN': initN, 'trade_off': 3, 'Meas_Noise': 0.11}

    data_param_Base = data_param.copy()
    data_param_Base['Nc'] = 1
    data_param_Base['C'] = [19]
    data_param_Base['nDim'] = data_param_Base['Nc'] + data_param_Base['Nx']

    X_train, y_train = all_data_collect()

    key = 'CoCa_Base'
    cont_kernel_name = 'Matern52'
    mu_x, std_x, mu_y, std_y, data_norm, result_norm = Scaling_data(X_train, y_train)
    data_norm[:, 0:1] = X_train[:, 0:1]
    data_norm[:, -1:] = X_train[:, -1:]

    X_test_sc = X_test
    X_test_sc[:, 1:-1] = np.divide((X_test[:, 1:-1] - mu_x[1:-1]), std_x[1:-1])

    data_mod = dataprep(data_norm, data_param_Base, key)
    data_mod_ts = dataprep(X_test_sc, data_param_Base, key)
    
    kernel = get_kernel(data_param_Base, cont_kernel_name)
    gp_dummy = GPy.models.GPRegression(data_mod, result_norm, kernel)
    gp_dummy.optimize("bfgs", max_iters=10000)

    y_pred_tr = np.mean(gp_dummy.posterior_samples_f(data_mod, 10000), 2)
    y_pred_ts = np.mean(gp_dummy.posterior_samples_f(data_mod_ts, 10000), 2)

    target = y_pred_ts * std_y + mu_y
    #
    # plt.scatter(result_norm, y_pred_tr)
    # plt.plot(result_norm, result_norm)

    return target



def all_data_collect():
    Stock_solid = pd.read_excel('CarbonSourceInfo.xlsx', 'Stocks_solid')
    Stock_liquid = pd.read_excel('CarbonSourceInfo.xlsx', 'Stocks_liquid')

    Carbon_Names = Stock_solid['Carbon Source'].values.tolist()
    Carbon_Names.append(Stock_liquid['Carbon Source'][1])
    Carbon_Names.append(Stock_liquid['Carbon Source'][2])

    Carbon_Ub = [50] * 17  # [g/L]
    Carbon_Ub.append(10)  # Glycerol [mL/L]
    Carbon_Ub.append(50)  # Ethanol [mL/L]

    Mol_List = ['KPhaffii_HSA', 'KPhaffii_RBDJ', ]  # , 'KPhaffii_RBDJ', 'Kphaffii_Trastuzumab'
    Data_Molecules = {}
    for m in Mol_List:
        Data_Molecules[m] = pd.read_excel("KPhaffii_Experiments.xlsx", m).iloc[:, 1:]
        for i in range(Data_Molecules[m].shape[0]):
            Data_Molecules[m].iloc[i, 0] = Carbon_Names.index(Data_Molecules[m].iloc[i, 0])
            Data_Molecules[m].iloc[i, 1] = Data_Molecules[m].iloc[i, 1] / Carbon_Ub[Data_Molecules[m].iloc[i, 0]]
            Data_Molecules[m].iloc[i, 2:4] = Data_Molecules[m].iloc[i, 2:4] / 10

    data_modified_np = {}
    result_modified_np = {}
    cnt_m = 0

    Mol_List = ['KPhaffii_HSA', 'KPhaffii_RBDJ',
                'Kphaffii_RBDJ_Validation']  # , 'KPhaffii_RBDJ', 'Kphaffii_Trastuzumab'
    Data_Molecules = {}
    for m in Mol_List:
        Data_Molecules[m] = pd.read_excel("KPhaffii_Experiments.xlsx", m).iloc[:, 1:]
        for i in range(Data_Molecules[m].shape[0]):
            Data_Molecules[m].iloc[i, 0] = Carbon_Names.index(Data_Molecules[m].iloc[i, 0])
            Data_Molecules[m].iloc[i, 1] = Data_Molecules[m].iloc[i, 1] / Carbon_Ub[Data_Molecules[m].iloc[i, 0]]
            Data_Molecules[m].iloc[i, 2:4] = Data_Molecules[m].iloc[i, 2:4] / 10

    data_modified_np = {}
    result_modified_np = {}
    cnt_m = 0
    for m in Mol_List:
        data_modified = []
        result_modified = []
        data_init = Data_Molecules[m].iloc[:, 0:4].values.astype('float64')
        result_init = Data_Molecules[m]['SP [mg/L/OD600]'].values.reshape(-1, 1).astype('float64')
        for nc in range(data_init.shape[0]):
            data_modified.append(data_init[nc, :])
            result_modified.append(result_init[nc])

        temp1 = np.array(data_modified)
        if m != 'Kphaffii_RBDJ_Validation':
            data_modified_np[m] = np.concatenate((temp1, cnt_m * np.ones((temp1.shape[0], 1))), axis=1)
            result_modified_np[m] = np.array(result_modified).reshape(-1, 1)
        else:
            data_modified_np[m] = np.concatenate((temp1, np.ones((temp1.shape[0], 1))), axis=1)
            result_modified_np[m] = np.array(result_modified).reshape(-1, 1)

        cnt_m = cnt_m + 1

    data_ts = np.concatenate((data_modified_np['KPhaffii_RBDJ'], data_modified_np['Kphaffii_RBDJ_Validation']), axis=0)
    result_ts = np.concatenate((result_modified_np['KPhaffii_RBDJ'],
                                result_modified_np['Kphaffii_RBDJ_Validation']), axis=0) / 1.05

    # print(data_ts.shape)

    path = '/Users/harini/MIT Dropbox/Harini Narayanan/Harini Narayanan’s files/1_Home/Biotech/MediaOptimization/Bias_TransferLearning/CarbonSource/ValidationData/RBDJ/Set1/'

    Nround_check = [0, 1, 2, 3]
    cnt_r = 0
    for r in Nround_check:
        data_modified = []
        result_modified = []
        dat_read = pd.read_csv(path + "Exp/Reconstructed_Round" + str(r) + '_CoCaLEK.csv').iloc[:, 1:].values  #
        result_new = \
        pd.read_csv(path + "Exp/" + "Round" + str(r) + "_CoCaLEK/Round" + str(r) + "_Result_Summary_final.csv")[
            'Specific Productivity'].values.reshape(-1, 1)
        for nc in range(dat_read.shape[0]):
            data_modified.append(dat_read[nc, :])
            result_modified.append(result_new[nc])

        temp1 = np.array(data_modified)
        data_new = np.concatenate((temp1, 1 * np.ones((temp1.shape[0], 1))), axis=1)
        result_new_np = np.array(result_modified).reshape(-1, 1)

        #     if cnt_r == 0:
        #         data_ts = data_new
        #         result_ts = result_new_np
        #     else:
        data_ts = np.concatenate((data_ts, data_new), axis=0)
        result_ts = np.concatenate((result_ts, result_new_np), axis=0)
    #     cnt_r = cnt_r + 1

    for r in Nround_check:
        data_modified = []
        result_modified = []
        dat_read = pd.read_csv(path + "Exp/Reconstructed_Round" + str(r) + '_Coreg.csv').iloc[:, 1:].values  #
        result_new = \
        pd.read_csv(path + "Exp/" + "Round" + str(r) + "_Coreg/Round" + str(r) + "_Result_Summary_final.csv")[
            'Specific Productivity'].values.reshape(-1, 1)
        for nc in range(dat_read.shape[0]):
            data_modified.append(dat_read[nc, :])
            result_modified.append(result_new[nc])

        temp1 = np.array(data_modified)
        data_new = np.concatenate((temp1, 1 * np.ones((temp1.shape[0], 1))), axis=1)
        result_new_np = np.array(result_modified).reshape(-1, 1)

        data_ts = np.concatenate((data_ts, data_new), axis=0)
        result_ts = np.concatenate((result_ts, result_new_np), axis=0)

    ################### -----------------------------------------------------
    path = '/Users/harini/MIT Dropbox/Harini Narayanan/Harini Narayanan’s files/1_Home/Biotech/MediaOptimization/Bias_TransferLearning/CarbonSource/ValidationData/RBDJ/Set2/'

    Nround_check = [0]
    for r in Nround_check:
        data_modified = []
        result_modified = []
        dat_read = pd.read_csv(path + "Exp/Reconstructed_Round" + str(r) + '_CoCaLEK.csv').iloc[:, 1:].values  #
        result_new = \
        pd.read_csv(path + "Exp/" + "Round" + str(r) + "_CoCaLEK/Round" + str(r) + "_Result_Summary_final.csv")[
            'Specific Productivity'].values.reshape(-1, 1)
        for nc in range(dat_read.shape[0]):
            data_modified.append(dat_read[nc, :])
            result_modified.append(result_new[nc])

        temp1 = np.array(data_modified)
        data_new = np.concatenate((temp1, 1 * np.ones((temp1.shape[0], 1))), axis=1)
        result_new_np = np.array(result_modified).reshape(-1, 1)

        data_ts = np.concatenate((data_ts, data_new), axis=0)
        result_ts = np.concatenate((result_ts, result_new_np), axis=0)

    for r in Nround_check:
        data_modified = []
        result_modified = []
        dat_read = pd.read_csv(path + "Exp/Reconstructed_Round" + str(r) + '_Coreg.csv').iloc[:, 1:].values  #
        result_new = \
        pd.read_csv(path + "Exp/" + "Round" + str(r) + "_Coreg/Round" + str(r) + "_Result_Summary_final.csv")[
            'Specific Productivity'].values.reshape(-1, 1)
        for nc in range(dat_read.shape[0]):
            data_modified.append(dat_read[nc, :])
            result_modified.append(result_new[nc])

        temp1 = np.array(data_modified)
        data_new = np.concatenate((temp1, 1 * np.ones((temp1.shape[0], 1))), axis=1)
        result_new_np = np.array(result_modified).reshape(-1, 1)

        data_ts = np.concatenate((data_ts, data_new), axis=0)
        result_ts = np.concatenate((result_ts, result_new_np), axis=0)

    ################### -----------------------------------------------------

    path = '/Users/harini/MIT Dropbox/Harini Narayanan/Harini Narayanan’s files/1_Home/Biotech/MediaOptimization/Bias_TransferLearning/CarbonSource/ValidationData/RBDJ/Set3/'

    Nround_check = [0, 1, 2]
    for r in Nround_check:
        data_modified = []
        result_modified = []
        dat_read = pd.read_csv(path + "Exp/Reconstructed_Round" + str(r) + '_EmbInit.csv').iloc[:, 1:].values  #
        result_new = \
        pd.read_csv(path + "Exp/" + "Round" + str(r) + "_CoCaLEK_Init/Round" + str(r) + "_Result_Summary_final.csv")[
            'Specific Productivity'].values.reshape(-1, 1)
        for nc in range(dat_read.shape[0]):
            data_modified.append(dat_read[nc, :])
            result_modified.append(result_new[nc])

        temp1 = np.array(data_modified)
        data_new = np.concatenate((temp1, 1 * np.ones((temp1.shape[0], 1))), axis=1)
        result_new_np = np.array(result_modified).reshape(-1, 1)

        data_ts = np.concatenate((data_ts, data_new), axis=0)
        result_ts = np.concatenate((result_ts, result_new_np), axis=0)

    for r in Nround_check:
        data_modified = []
        result_modified = []
        dat_read = pd.read_csv(path + "Exp/Reconstructed_Round" + str(r) + '_EmbPrecompute.csv').iloc[:, 1:].values  #
        result_new = pd.read_csv(
            path + "Exp/" + "Round" + str(r) + "_CoCaLEK_precompute/Round" + str(r) + "_Result_Summary_final.csv")[
            'Specific Productivity'].values.reshape(-1, 1)
        for nc in range(dat_read.shape[0]):
            data_modified.append(dat_read[nc, :])
            result_modified.append(result_new[nc])

        temp1 = np.array(data_modified)
        data_new = np.concatenate((temp1, 1 * np.ones((temp1.shape[0], 1))), axis=1)
        result_new_np = np.array(result_modified).reshape(-1, 1)

        data_ts = np.concatenate((data_ts, data_new), axis=0)
        result_ts = np.concatenate((result_ts, result_new_np), axis=0)

    ################### -----------------------------------------------------
    path = '/Users/harini/MIT Dropbox/Harini Narayanan/Harini Narayanan’s files/1_Home/Biotech/MediaOptimization/Bias_TransferLearning/CarbonSource/ValidationData/RBDJ/Set4/'

    Nround_check = [0]
    for r in Nround_check:
        data_modified = []
        result_modified = []
        dat_read = pd.read_csv(path + "Exp/Reconstructed_Round" + str(r) + '_EmbInit.csv').iloc[:, 1:].values  #
        result_new = \
        pd.read_csv(path + "Exp/" + "Round" + str(r) + "_CoCaLEK_Init/Round" + str(r) + "_Result_Summary_final.csv")[
            'Specific Productivity'].values.reshape(-1, 1)
        for nc in range(dat_read.shape[0]):
            data_modified.append(dat_read[nc, :])
            result_modified.append(result_new[nc])

        temp1 = np.array(data_modified)
        data_new = np.concatenate((temp1, 1 * np.ones((temp1.shape[0], 1))), axis=1)
        result_new_np = np.array(result_modified).reshape(-1, 1)

        data_ts = np.concatenate((data_ts, data_new), axis=0)
        result_ts = np.concatenate((result_ts, result_new_np), axis=0)

    for r in Nround_check:
        data_modified = []
        result_modified = []
        dat_read = pd.read_csv(path + "Exp/Reconstructed_Round" + str(r) + '_EmbPrecompute.csv').iloc[:, 1:].values  #
        result_new = pd.read_csv(
            path + "Exp/" + "Round" + str(r) + "_CoCaLEK_precompute/Round" + str(r) + "_Result_Summary_final.csv")[
            'Specific Productivity'].values.reshape(-1, 1)
        for nc in range(dat_read.shape[0]):
            data_modified.append(dat_read[nc, :])
            result_modified.append(result_new[nc])

        temp1 = np.array(data_modified)
        data_new = np.concatenate((temp1, 1 * np.ones((temp1.shape[0], 1))), axis=1)
        result_new_np = np.array(result_modified).reshape(-1, 1)

        data_ts = np.concatenate((data_ts, data_new), axis=0)
        result_ts = np.concatenate((result_ts, result_new_np), axis=0)

    # print(data_ts.shape)

    path = '/Users/harini/MIT Dropbox/Harini Narayanan/Harini Narayanan’s files/1_Home/Biotech/MediaOptimization/Bias_TransferLearning/CarbonSource/'
    Nround = 6
    path2 = path + 'Exp/RBDJ/'

    for r in range(Nround):
        data_modified = []
        result_modified = []
        dat_read = pd.read_csv(
            path + "Codes" + "/Round" + str(r) + '/Reconstructed_Round' + str(r) + "_Coreg.csv").iloc[:, 1:].values  #
        result_new = pd.read_csv(path2 + "Round" + str(r) + "_Coreg/Round" + str(r) + "_Result_Summary_final.csv")[
            'Specific Productivity'].values.reshape(-1, 1)

        for nc in range(dat_read.shape[0]):
            data_modified.append(dat_read[nc, :])
            result_modified.append(result_new[nc])

        temp1 = np.array(data_modified)
        data_new = np.concatenate((temp1, 1 * np.ones((temp1.shape[0], 1))), axis=1)
        result_new_np = np.array(result_modified).reshape(-1, 1)

        #     if r == 0:
        #         data_ts = data_new
        #         result_ts = result_new_np
        #     else:
        data_ts = np.concatenate((data_ts, data_new), axis=0)
        result_ts = np.concatenate((result_ts, result_new_np), axis=0)

    # print(data_ts.shape)

    path = '/Users/harini/MIT Dropbox/Harini Narayanan/Harini Narayanan’s files/1_Home/Biotech/MediaOptimization/Bias_TransferLearning/CarbonSource/'
    Nround = 6
    path2 = path + 'Exp/RBDJ/'

    for r in range(Nround):
        data_modified = []
        result_modified = []
        dat_read = pd.read_csv(
            path + "Codes" + "/Round" + str(r) + '/Reconstructed_Round' + str(r) + "_CoCaLEK.csv").iloc[:, 1:].values  #
        result_new = pd.read_csv(path2 + "Round" + str(r) + "_CoCaLEK/Round" + str(r) + "_Result_Summary_final.csv")[
            'Specific Productivity'].values.reshape(-1, 1)

        for nc in range(dat_read.shape[0]):
            data_modified.append(dat_read[nc, :])
            result_modified.append(result_new[nc])

        temp1 = np.array(data_modified)
        data_new = np.concatenate((temp1, 1 * np.ones((temp1.shape[0], 1))), axis=1)
        result_new_np = np.array(result_modified).reshape(-1, 1)

        #     if r == 0:
        #         data_ts = data_new
        #         result_ts = result_new_np
        #     else:
        data_ts = np.concatenate((data_ts, data_new), axis=0)
        result_ts = np.concatenate((result_ts, result_new_np), axis=0)

    # print(data_ts.shape)
    
    X_train = data_ts
    y_train = result_ts
    return X_train, y_train