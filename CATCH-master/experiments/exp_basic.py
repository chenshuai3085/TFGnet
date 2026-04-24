import os
import torch
from model import Transformer, Informer, Reformer, Flowformer, Flashformer, \
    iTransformer, iInformer, iReformer, iFlowformer, iFlashformer, CATCH, DualBranch, TFGNet, TFGNet_v2, TFGNet_v3, TFGNet_v4, TFGNet_v5, TFGNet_v6, TFGNet_v7, TFGNet_v8, TFGNet_v8b, TFGNet_v8c, TFGNet_v9, TFGNet_v8d, TFGNet_v8e, TFGNet_v10, TFGNet_v10b, TFGNet_v10c, TFGNet_v11, TFGNet_v11b, TFGNet_dlinear, TFGNet_v12, TFGNet_v13, TFGNet_v14, TFGNet_v15, TFGNet_v16, TFGNet_v17, TFGNet_v17b, TFGNet_v18, TFGNet_v18b, TFGNet_v19, TFGNet_v20, TFGNet_v20b, TFGNet_v21, TFGNet_v21b, TFGNet_v22, TFGNet_v23, TFGNet_v24, TFGNet_v25, TFGNet_v26, TFGNet_v26b, TFGNet_v27, TFGNet_v28, TFGNet_v28b, TFGNet_v29, TFGNet_v29b, TFGNet_v30, TFGNet_v30b, TFGNet_v31, TFGNet_v32, TFGNet_v33, TFGNet_v33b, TFGNet_v34, TFGNet_v35, TFGNet_v33c, TFGNet_v36, TFGNet_v37, TFGNet_v38, TFGNet_v39, TFGNet_v40, TFGNet_v41, TFGNet_v42, TFGNet_v43, TFGNet_v44, TFGNet_v45, TFGNet_v46, TFGNet_v47, TFGNet_v48, TFGNet_v49, TFGNet_v50, TFGNet_v51, TFGNet_v52, TFGNet_v53, TFGNet_v54, TFGNet_v55, TFGNet_v56, TFGNet_v57, TFGNet_v58, TFGNet_v59, TFGNet_v60, TFGNet_v61, TFGNet_v62, TFGNet_v63, TFGNet_v64, TFGNet_v65, TFGNet_v66, TFGNet_v67, TFGNet_v68, TFGNet_v69, TFGNet_v70, TFGNet_v71, TFGNet_v72, TFGNet_v73, TFGNet_v74, TFGNet_v75, TFGNet_v76, TFGNet_v77, TFGNet_v78, TFGNet_v79, TFGNet_v80, TFGNet_v81, TFGNet_v82, TFGNet_v83, TFGNet_v84, TFGNet_v85, TFGNet_v86, TFGNet_v87, TFGNet_v88, TFGNet_v89, TFGNet_v90, TFGNet_v91, TFGNet_v92, TFGNet_v93, TFGNet_v94, TFGNet_v95, TFGNet_v96, TFGNet_v97, TFGNet_v98, TFGNet_v99, TFGNet_v100, TFGNet_v101, TFGNet_v102, TFGNet_v103, TFGNet_v104, TFGNet_v105, TFGNet_v106, TFGNet_v107, TFGNet_v107b, TFGNet_v108, TFGNet_v109, TFGNet_v110, TFGNet_v111, TFGNet_v112, TFGNet_v113, TFGNet_v114, TFGNet_v115, TFGNet_v116, TFGNet_v117, TFGNet_v118, TFGNet_v119, TFGNet_v120, TFGNet_v121, TFGNet_v122, TFGNet_v123, TFGNet_v124, TFGNet_v125, TFGNet_v126, TFGNet_v127, TFGNet_v128, TFGNet_v129, TFGNet_v130, TFGNet_v131, TFGNet_v132, TFGNet_v133, TFGNet_v134, TFGNet_v135, TFGNet_v136, TFGNet_v137, TFGNet_v138, TFGNet_v139, TFGNet_v140, TFGNet_v141
from model import TFGNet_ablation
# Create module-like wrappers for ablation variants
import types
for _name in ['NoGlobal', 'NoFreq', 'NoDecomp', 'NoFusion']:
    _mod = types.ModuleType(f'TFGNet_{_name}')
    _mod.Model = getattr(TFGNet_ablation, f'Model_{_name}')
    locals()[f'TFGNet_{_name}'] = _mod


class Exp_Basic(object):
    def __init__(self, args):
        self.args = args
        self.model_dict = {
            'Transformer': Transformer,
            'Informer': Informer,
            'Reformer': Reformer,
            'Flowformer': Flowformer,
            'Flashformer': Flashformer,
            'iTransformer': iTransformer,
            'iInformer': iInformer,
            'iReformer': iReformer,
            'iFlowformer': iFlowformer,
            'iFlashformer': iFlashformer,
            'CATCH': CATCH,
            'DualBranch': DualBranch,
            'TFGNet': TFGNet,
            'TFGNet_v2': TFGNet_v2,
            'TFGNet_v3': TFGNet_v3,
            'TFGNet_v4': TFGNet_v4,
            'TFGNet_v5': TFGNet_v5,
            'TFGNet_v6': TFGNet_v6,
            'TFGNet_v7': TFGNet_v7,
            'TFGNet_v8': TFGNet_v8,
            'TFGNet_v8b': TFGNet_v8b,
            'TFGNet_v8c': TFGNet_v8c,
            'TFGNet_v9': TFGNet_v9,
            'TFGNet_v8d': TFGNet_v8d,
            'TFGNet_v8e': TFGNet_v8e,
            'TFGNet_v10': TFGNet_v10,
            'TFGNet_v10b': TFGNet_v10b,
            'TFGNet_v10c': TFGNet_v10c,
            'TFGNet_v11': TFGNet_v11,
            'TFGNet_v11b': TFGNet_v11b,
            'TFGNet_dlinear': TFGNet_dlinear,
            'TFGNet_v12': TFGNet_v12,
            'TFGNet_v13': TFGNet_v13,
            'TFGNet_v14': TFGNet_v14,
            'TFGNet_v15': TFGNet_v15,
            'TFGNet_v16': TFGNet_v16,
            'TFGNet_v17': TFGNet_v17,
            'TFGNet_v17b': TFGNet_v17b,
            'TFGNet_v18': TFGNet_v18,
            'TFGNet_v18b': TFGNet_v18b,
            'TFGNet_v19': TFGNet_v19,
            'TFGNet_v20': TFGNet_v20,
            'TFGNet_v20b': TFGNet_v20b,
            'TFGNet_v21': TFGNet_v21,
            'TFGNet_v21b': TFGNet_v21b,
            'TFGNet_v22': TFGNet_v22,
            'TFGNet_v23': TFGNet_v23,
            'TFGNet_v24': TFGNet_v24,
            'TFGNet_v25': TFGNet_v25,
            'TFGNet_v26': TFGNet_v26,
            'TFGNet_v26b': TFGNet_v26b,
            'TFGNet_v27': TFGNet_v27,
            'TFGNet_v28': TFGNet_v28,
            'TFGNet_v28b': TFGNet_v28b,
            'TFGNet_v29': TFGNet_v29,
            'TFGNet_v29b': TFGNet_v29b,
            'TFGNet_v30': TFGNet_v30,
            'TFGNet_v30b': TFGNet_v30b,
            'TFGNet_v31': TFGNet_v31,
            'TFGNet_v32': TFGNet_v32,
            'TFGNet_v33': TFGNet_v33,
            'TFGNet_v33b': TFGNet_v33b,
            'TFGNet_v34': TFGNet_v34,
            'TFGNet_v35': TFGNet_v35,
            'TFGNet_v33c': TFGNet_v33c,
            'TFGNet_v36': TFGNet_v36,
            'TFGNet_v37': TFGNet_v37,
            'TFGNet_v38': TFGNet_v38,
            'TFGNet_v39': TFGNet_v39,
            'TFGNet_v40': TFGNet_v40,
            'TFGNet_v41': TFGNet_v41,
            'TFGNet_v42': TFGNet_v42,
            'TFGNet_v43': TFGNet_v43,
            'TFGNet_v44': TFGNet_v44,
            'TFGNet_v45': TFGNet_v45,
            'TFGNet_v46': TFGNet_v46,
            'TFGNet_v47': TFGNet_v47,
            'TFGNet_v48': TFGNet_v48,
            'TFGNet_v49': TFGNet_v49,
            'TFGNet_v50': TFGNet_v50,
            'TFGNet_v51': TFGNet_v51,
            'TFGNet_v52': TFGNet_v52,
            'TFGNet_v53': TFGNet_v53,
            'TFGNet_v54': TFGNet_v54,
            'TFGNet_v55': TFGNet_v55,
            'TFGNet_v56': TFGNet_v56,
            'TFGNet_v57': TFGNet_v57,
            'TFGNet_v58': TFGNet_v58,
            'TFGNet_v59': TFGNet_v59,
            'TFGNet_v60': TFGNet_v60,
            'TFGNet_v61': TFGNet_v61,
            'TFGNet_v62': TFGNet_v62,
            'TFGNet_v63': TFGNet_v63,
            'TFGNet_v64': TFGNet_v64,
            'TFGNet_v65': TFGNet_v65,
            'TFGNet_v66': TFGNet_v66,
            'TFGNet_v67': TFGNet_v67,
            'TFGNet_v68': TFGNet_v68,
            'TFGNet_v69': TFGNet_v69,
            'TFGNet_v70': TFGNet_v70,
            'TFGNet_v71': TFGNet_v71,
            'TFGNet_v72': TFGNet_v72,
            'TFGNet_v73': TFGNet_v73,
            'TFGNet_v74': TFGNet_v74,
            'TFGNet_v75': TFGNet_v75,
            'TFGNet_v76': TFGNet_v76,
            'TFGNet_v77': TFGNet_v77,
            'TFGNet_v78': TFGNet_v78,
            'TFGNet_v79': TFGNet_v79,
            'TFGNet_v80': TFGNet_v80,
            'TFGNet_v81': TFGNet_v81,
            'TFGNet_v82': TFGNet_v82,
            'TFGNet_v83': TFGNet_v83,
            'TFGNet_v84': TFGNet_v84,
            'TFGNet_v85': TFGNet_v85,
            'TFGNet_v86': TFGNet_v86,
            'TFGNet_v87': TFGNet_v87,
            'TFGNet_v88': TFGNet_v88,
            'TFGNet_v89': TFGNet_v89,
            'TFGNet_v90': TFGNet_v90,
            'TFGNet_v91': TFGNet_v91,
            'TFGNet_v92': TFGNet_v92,
            'TFGNet_v93': TFGNet_v93,
            'TFGNet_v94': TFGNet_v94,
            'TFGNet_v95': TFGNet_v95,
            'TFGNet_v96': TFGNet_v96,
            'TFGNet_v97': TFGNet_v97,
            'TFGNet_v98': TFGNet_v98,
            'TFGNet_v99': TFGNet_v99,
            'TFGNet_v100': TFGNet_v100,
            'TFGNet_v101': TFGNet_v101,
            'TFGNet_v102': TFGNet_v102,
            'TFGNet_v103': TFGNet_v103,
            'TFGNet_v104': TFGNet_v104,
            'TFGNet_v105': TFGNet_v105,
            'TFGNet_v106': TFGNet_v106,
            'TFGNet_v107': TFGNet_v107,
            'TFGNet_v107b': TFGNet_v107b,
            'TFGNet_v108': TFGNet_v108,
            'TFGNet_v109': TFGNet_v109,
            'TFGNet_v110': TFGNet_v110,
            'TFGNet_v111': TFGNet_v111,
            'TFGNet_v112': TFGNet_v112,
            'TFGNet_v113': TFGNet_v113,
            'TFGNet_v114': TFGNet_v114,
            'TFGNet_v115': TFGNet_v115,
            'TFGNet_v116': TFGNet_v116,
            'TFGNet_v117': TFGNet_v117,
            'TFGNet_v118': TFGNet_v118,
            'TFGNet_v119': TFGNet_v119,
            'TFGNet_v120': TFGNet_v120,
            'TFGNet_v121': TFGNet_v121,
            'TFGNet_v122': TFGNet_v122,
            'TFGNet_v123': TFGNet_v123,
            'TFGNet_v124': TFGNet_v124,
            'TFGNet_v125': TFGNet_v125,
            'TFGNet_v126': TFGNet_v126,
            'TFGNet_v127': TFGNet_v127,
            'TFGNet_v128': TFGNet_v128,
            'TFGNet_v129': TFGNet_v129,
            'TFGNet_v130': TFGNet_v130,
            'TFGNet_v131': TFGNet_v131,
            'TFGNet_v132': TFGNet_v132,
            'TFGNet_v133': TFGNet_v133,
            'TFGNet_v134': TFGNet_v134,
            'TFGNet_v135': TFGNet_v135,
            'TFGNet_v136': TFGNet_v136,
            'TFGNet_v137': TFGNet_v137,
            'TFGNet_v138': TFGNet_v138,
            'TFGNet_v139': TFGNet_v139,
            'TFGNet_v140': TFGNet_v140,
            'TFGNet_v141': TFGNet_v141,
            'TFGNet_NoGlobal': TFGNet_NoGlobal,
            'TFGNet_NoFreq': TFGNet_NoFreq,
            'TFGNet_NoDecomp': TFGNet_NoDecomp,
            'TFGNet_NoFusion': TFGNet_NoFusion
        }
        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)

    def _build_model(self):
        raise NotImplementedError
        return None

    def _acquire_device(self):
        if self.args.use_gpu:
            # os.environ["CUDA_VISIBLE_DEVICES"] = str(
            #     self.args.gpu) if not self.args.use_multi_gpu else self.args.devices
            device = torch.device('cuda:{}'.format(self.args.gpu))
            print('Use GPU: cuda:{}'.format(self.args.gpu))
        else:
            device = torch.device('cpu')
            print('Use CPU')
        return device

    def _get_data(self):
        pass

    def vali(self):
        pass

    def train(self):
        pass

    def test(self):
        pass
