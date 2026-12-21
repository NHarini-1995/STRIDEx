# =============================================================================
# Running the design iterations
# =============================================================================
import numpy as np
import pandas as pd
import GPy
from matplotlib import pyplot as plt
from methods.DataPrep import dataprep
from methods.GetKernel import Scaling_data, get_kernel
from InsilicoSimulator import data_generation
from Run_Designs import design_experiments, design_initial_experiments
from methods.DataPrep import dataprep


def design_generation(init_size, batch_size_sub, max_iter,rep_no):
    Stock_solid = pd.read_excel('CarbonSourceInfo.xlsx', 'Stocks_solid')
    Stock_liquid = pd.read_excel('CarbonSourceInfo.xlsx', 'Stocks_liquid')

    Carbon_Names = Stock_solid['Carbon Source'].values.tolist()
    Carbon_Names.append(Stock_liquid['Carbon Source'][1])
    Carbon_Names.append(Stock_liquid['Carbon Source'][2])

    Carbon_Ub = [50] * 17  # [g/L]
    Carbon_Ub.append(10)  # Glycerol [mL/L]
    Carbon_Ub.append(50)  # Ethanol [mL/L]

    Mol_List = ['KPhaffii_HSA']  # , 'KPhaffii_RBDJ', 'Kphaffii_Trastuzumab'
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
        data_modified_np[m] = np.concatenate((temp1, cnt_m * np.ones((temp1.shape[0], 1))), axis=1)
        result_modified_np[m] = np.array(result_modified).reshape(-1, 1)

        cnt_m = cnt_m + 1

    initN = init_size
    Nc = 2
    C_list = [2, 19]  #
    assert Nc == len(C_list)
    Nx = 3
    nDim = Nc + Nx
    bounds = [{'name': 'Carbon_Type', 'type': 'categorical', 'domain': np.arange(0, 19)},  # Carbon Source type
              {'name': 'Conc_Carbon', 'type': 'continuous', 'domain': (0, 1)},
              {'name': 'Gly_OG', 'type': 'continuous', 'domain': (0, 1)},
              {'name': 'Met_Prod', 'type': 'continuous', 'domain': (0, 1)}]

    # 0 - lb and 1 - ub
    data_param = {'C': C_list, 'Nc': Nc, 'Nx': Nx, 'nDim': Nc + Nx, 'bounds': bounds, 'approach_type': 'CoCa',
                  'prob_type': 'UnConstrained', 'initN': initN, 'trade_off': 3, 'Meas_Noise': 0.1, 'batch_size': 11}

    data_param_CoCaLEK = data_param.copy()
    data_param_CoCaLEK['Nc'] = 1
    data_param_CoCaLEK['C'] = [19]
    data_param_CoCaLEK['nDim'] = data_param_CoCaLEK['Nc'] + data_param_CoCaLEK['Nx']
    data_param_CoCaLEK['approach_type'] = 'CoCa_LEK'
    data_param_CoCaLEK['Noutput'] = 2
    data_param_CoCaLEK['Nlatent'] = 2
    data_param_CoCaLEK['Var_unsc'] = list(np.arange(0, data_param_CoCaLEK['Nc'])) + list(
        np.arange(data_param_CoCaLEK['nDim'],
                  data_param_CoCaLEK['nDim'] + data_param_CoCaLEK['Noutput']))
    data_param_CoCaLEK['BiasTL'] = True
    data_param_CoCaLEK['SampleSystem'] = False
    data_param_CoCaLEK['SystemID'] = 1
    cont_kernel_name = 'Matern52'
    random_seed = 67
    background_model_parameter = 'pre_ModelBackground_CoCaLEK_'+str(init_size)+ '_'+str(batch_size_sub)+'_'+str(rep_no)+ '.pkl'
    Exp0 = design_initial_experiments(data_param_CoCaLEK, initN, 'dummy_file.csv',
                                      random_seed, background_model_parameter)


    # path = '../Exp/RBDJ/'

    for iter in np.arange(5,max_iter):
        data = data_modified_np['KPhaffii_HSA']
        result = result_modified_np['KPhaffii_HSA']
        print(data.shape)
        for r in range(iter):
            data_modified = []
            result_modified = []
            dat_read = pd.read_csv("./Round" + str(r) + '/Round' + str(r) +'_'+str(init_size)+ '_'+str(batch_size_sub)+'_'+str(rep_no)+".csv").iloc[:,
                       1:].values  #
            result_new = pd.read_csv(
            "./Round" + str(r) + '/Target' + str(r) + '_' + str(init_size) + '_' + str(batch_size_sub) +'_'+str(rep_no)+ ".csv").iloc[:,1:].values
            # print(result_new.shape)

            for nc in range(dat_read.shape[0]):
                data_modified.append(dat_read[nc, :4])
                result_modified.append(result_new[nc])

            temp1 = np.array(data_modified)
            data_new = np.concatenate((temp1, 1 * np.ones((temp1.shape[0], 1))), axis=1)
            # # result_new = data_generation(data_new)  # [:, :4]
            # # pd.DataFrame(result_new).to_csv(
            # #     "./Round" + str(r) + '/Target' + str(r) + '_' + str(init_size) + '_' + str(batch_size_sub) + ".csv")
            #
            # for nc in range(dat_read.shape[0]):

            result_new_np = np.array(result_modified).reshape(-1, 1)

            data = np.concatenate((data, data_new), axis=0)
            result = np.concatenate((result, result_new_np), axis=0)

        key = 'CoCa_LEK'
        data_mod = dataprep(data, data_param_CoCaLEK, key)

        method = 'constant_liar'
        output_file_name = "./Round" + str(iter) + '/Round' + str(iter) +'_'+str(init_size)+ '_'+str(batch_size_sub)+'_'+str(rep_no) #+""
        new_model_parameter = './Round' +str(iter) + '/' + str(iter) + '_ModelBackground_CoCaLEK_'+ str(init_size)+ '_'+str(batch_size_sub)+'_'+str(rep_no)+'.pkl'

        if iter == 0:
            batch_size = init_size
            background_model_parameter = 'pre_ModelBackground_CoCaLEK_'+str(init_size)+ '_'+str(batch_size_sub)+'_'+str(rep_no)+ '.pkl'
        else:
            batch_size = batch_size_sub
            background_model_parameter = './Round' +str(iter-1) + '/' + str(iter-1) + '_ModelBackground_CoCaLEK_'+ str(init_size)+ '_'+str(batch_size_sub)+'_'+str(rep_no)+'.pkl'

        z_next, gp_actual = design_experiments(data_mod, result, batch_size, method, background_model_parameter,
                                               new_model_parameter, output_file_name)
        
        
        z_next_app = np.concatenate((z_next[:,:4], 1 * np.ones((z_next.shape[0], 1))), axis=1)
        target = data_generation(z_next_app)  # [:, :4]
        pd.DataFrame(target).to_csv(
            "./Round" + str(iter) + '/Target' + str(iter) + '_' + str(init_size) + '_' + str(batch_size_sub) +'_'+str(rep_no)+ ".csv")
        
