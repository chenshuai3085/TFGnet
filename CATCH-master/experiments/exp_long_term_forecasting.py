from data_provider.data_factory import data_provider
from experiments.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.metrics import metric
from ts_benchmark.baselines.catch.utils.fre_rec_loss import frequency_loss
import torch
import torch.nn as nn
from torch import optim
import os
import time
import warnings
import numpy as np

warnings.filterwarnings('ignore')


class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        super(Exp_Long_Term_Forecast, self).__init__(args)

    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        use_adamw = getattr(self.args, 'use_adamw', False)
        weight_decay = getattr(self.args, 'weight_decay', 0.0)
        if use_adamw or weight_decay > 0:
            model_optim = optim.AdamW(self.model.parameters(), lr=self.args.learning_rate, weight_decay=weight_decay)
        else:
            model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        if getattr(self.args, 'loss', 'MSE') == 'ATAN_MAE':
            criterion = nn.L1Loss()
        else:
            criterion = nn.MSELoss()
        return criterion

    def _get_atan_weights(self):
        """Arctangent temporal weighting (xPatch/interPDN-style)."""
        import math
        pred_len = self.args.pred_len
        w = [-1 * math.atan(i + 1) + math.pi / 4 + 1 for i in range(pred_len)]
        return torch.tensor(w, dtype=torch.float32).unsqueeze(0).unsqueeze(-1)

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                if 'PEMS' in self.args.data or 'Solar' in self.args.data:
                    batch_x_mark = None
                    batch_y_mark = None
                else:
                    batch_x_mark = batch_x_mark.float().to(self.device)
                    batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                        if self.args.model in ['CATCH', 'DualBranch'] or self.args.model.startswith('TFGNet'):
                            outputs = outputs[0] # CATCH 的第 0 个返回值即为预测的序列输出
                        elif self.args.output_attention:
                            outputs = outputs[0]
                else:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                    if self.args.model in ['CATCH', 'DualBranch'] or self.args.model.startswith('TFGNet'):
                        outputs = outputs[0] # CATCH 的第 0 个返回值即为预测的序列输出
                    elif self.args.output_attention:
                        outputs = outputs[0]
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                pred = outputs.detach().cpu()
                true = batch_y.detach().cpu()

                if getattr(self.args, 'loss', 'MSE') == 'ATAN_MAE':
                    atan_w_cpu = self._get_atan_weights()
                    loss = criterion(pred * atan_w_cpu, true * atan_w_cpu)
                else:
                    loss = criterion(pred, true)

                total_loss.append(loss)
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()
        use_atan = getattr(self.args, 'loss', 'MSE') == 'ATAN_MAE'
        if use_atan:
            atan_w = self._get_atan_weights().to(self.device)
        freq_criterion = frequency_loss(self.args).to(self.device)

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                if 'PEMS' in self.args.data or 'Solar' in self.args.data:
                    batch_x_mark = None
                    batch_y_mark = None
                else:
                    batch_x_mark = batch_x_mark.float().to(self.device)
                    batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # encoder - decoder
                # ------ 修改这部分：处理模型的输出 ------
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        # For TFGNet_v5: pass target for diffusion training
                        if self.args.model == 'TFGNet_v5':
                            f_dim = -1 if self.args.features == 'MS' else 0
                            target_for_model = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark, target=target_for_model)
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                        if self.args.model in ['CATCH', 'DualBranch'] or self.args.model.startswith('TFGNet'):
                            outputs, complex_z, dcloss = outputs
                            f_dim = -1 if self.args.features == 'MS' else 0
                            outputs = outputs[:, -self.args.pred_len:, f_dim:]
                            batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                            if use_atan:
                                loss_mse = criterion(outputs * atan_w, batch_y * atan_w)
                            else:
                                loss_mse = criterion(outputs, batch_y)

                            if self.args.model in ['TFGNet_v7', 'TFGNet_v8', 'TFGNet_v8b', 'TFGNet_v8c', 'TFGNet_v9', 'TFGNet_v8d', 'TFGNet_v8e', 'TFGNet_v10', 'TFGNet_v10b', 'TFGNet_v10c', 'TFGNet_v11', 'TFGNet_v11b', 'TFGNet_dlinear', 'TFGNet_v12', 'TFGNet_v13', 'TFGNet_v14', 'TFGNet_v15', 'TFGNet_v16', 'TFGNet_v17', 'TFGNet_v17b', 'TFGNet_v18', 'TFGNet_v18b', 'TFGNet_v19', 'TFGNet_v20', 'TFGNet_v20b', 'TFGNet_v21', 'TFGNet_v21b', 'TFGNet_v22', 'TFGNet_v23', 'TFGNet_v24', 'TFGNet_v25', 'TFGNet_v26', 'TFGNet_v26b', 'TFGNet_v27', 'TFGNet_v28', 'TFGNet_v28b', 'TFGNet_v29', 'TFGNet_v29b', 'TFGNet_v30', 'TFGNet_v30b', 'TFGNet_v31', 'TFGNet_v32', 'TFGNet_v33', 'TFGNet_v33b', 'TFGNet_v34', 'TFGNet_v35', 'TFGNet_v33c', 'TFGNet_v36', 'TFGNet_v37', 'TFGNet_v38', 'TFGNet_v39', 'TFGNet_v40', 'TFGNet_v41', 'TFGNet_v42', 'TFGNet_v43', 'TFGNet_v44', 'TFGNet_v45', 'TFGNet_v46', 'TFGNet_v47', 'TFGNet_v48', 'TFGNet_v49', 'TFGNet_v50', 'TFGNet_v51', 'TFGNet_v52', 'TFGNet_v53', 'TFGNet_v54', 'TFGNet_v55', 'TFGNet_v56', 'TFGNet_v57', 'TFGNet_v58', 'TFGNet_v59', 'TFGNet_v60', 'TFGNet_v61', 'TFGNet_v62', 'TFGNet_v63', 'TFGNet_v64', 'TFGNet_v65', 'TFGNet_v66', 'TFGNet_v67', 'TFGNet_v68', 'TFGNet_v69', 'TFGNet_v70', 'TFGNet_v71', 'TFGNet_v72', 'TFGNet_v73', 'TFGNet_v74', 'TFGNet_v75', 'TFGNet_v76', 'TFGNet_v77', 'TFGNet_v78', 'TFGNet_v79', 'TFGNet_v80', 'TFGNet_v81', 'TFGNet_v82', 'TFGNet_v83', 'TFGNet_v84', 'TFGNet_v85', 'TFGNet_v86', 'TFGNet_v87', 'TFGNet_v88', 'TFGNet_v89', 'TFGNet_v90', 'TFGNet_v91', 'TFGNet_v92', 'TFGNet_v93', 'TFGNet_v94', 'TFGNet_v95', 'TFGNet_v96', 'TFGNet_v97', 'TFGNet_v98', 'TFGNet_v99', 'TFGNet_v101', 'TFGNet_v102', 'TFGNet_v103', 'TFGNet_v104', 'TFGNet_v105', 'TFGNet_v106', 'TFGNet_v107', 'TFGNet_v107b', 'TFGNet_v108', 'TFGNet_v109', 'TFGNet_v110', 'TFGNet_v111', 'TFGNet_v112', 'TFGNet_v113', 'TFGNet_v114', 'TFGNet_v115', 'TFGNet_v116', 'TFGNet_v117', 'TFGNet_v118', 'TFGNet_v120', 'TFGNet_v121', 'TFGNet_v122', 'TFGNet_v123', 'TFGNet_v124', 'TFGNet_v125', 'TFGNet_v126', 'TFGNet_v127', 'TFGNet_v128', 'TFGNet_v129', 'TFGNet_v130', 'TFGNet_v131', 'TFGNet_v132', 'TFGNet_v133', 'TFGNet_v134', 'TFGNet_v135', 'TFGNet_v136', 'TFGNet_v137', 'TFGNet_v138', 'TFGNet_v139', 'TFGNet_v140', 'TFGNet_v141']:
                                aux_loss = complex_z
                                loss = loss_mse + aux_loss
                                if getattr(self.args, 'use_fredf', False):
                                    pred_freq = torch.fft.rfft(outputs.float(), dim=1)
                                    true_freq = torch.fft.rfft(batch_y.float(), dim=1)
                                    fredf_loss = (pred_freq - true_freq).abs().mean()
                                    loss = loss + self.args.lambda_fredf * fredf_loss
                            elif self.args.model in ['TFGNet_v100', 'TFGNet_v119']:
                                log_var = complex_z[:, -self.args.pred_len:, f_dim:]
                                nll_loss = 0.5 * (log_var + (batch_y - outputs.detach()) ** 2 / torch.exp(log_var)).mean()
                                loss = loss_mse + 0.1 * nll_loss
                            elif self.args.model == 'TFGNet_v6':
                                # TFGNet_v6: complex_z is log_var for probabilistic loss
                                log_var = complex_z
                                lambda_prob = getattr(self.args, 'lambda_prob', 0.1)
                                if lambda_prob > 0:
                                    nll_loss = 0.5 * (log_var + (batch_y - outputs.detach()) ** 2 / torch.exp(log_var)).mean()
                                    loss = loss_mse + lambda_prob * nll_loss
                                else:
                                    loss = loss_mse
                            else:
                                # Frequency loss: normalize target using the appropriate RevIN
                                base_model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
                                if self.args.model.startswith('TFGNet'):
                                    # TFGNet uses a single top-level RevIN; use stored stats
                                    norm_target = base_model.revin(batch_y, 'transform')
                                else:
                                    catch_model = getattr(base_model, 'catch_branch', getattr(base_model, 'catch', None))
                                    norm_target = catch_model.revin_layer(batch_y, 'transform')

                                loss_freq = freq_criterion(complex_z, norm_target)
                                loss = loss_mse + self.args.auxi_lambda * loss_freq + self.args.regular_lambda * dcloss
                        else:
                            if self.args.output_attention:
                                outputs = outputs[0]
                            f_dim = -1 if self.args.features == 'MS' else 0
                            outputs = outputs[:, -self.args.pred_len:, f_dim:]
                            batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                            loss = criterion(outputs, batch_y)

                        train_loss.append(loss.item())
                else:
                    # For TFGNet_v5: pass target for diffusion training
                    if self.args.model == 'TFGNet_v5':
                        f_dim = -1 if self.args.features == 'MS' else 0
                        target_for_model = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark, target=target_for_model)
                    else:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                    if self.args.model in ['CATCH', 'DualBranch'] or self.args.model.startswith('TFGNet'):
                        outputs, complex_z, dcloss = outputs
                        f_dim = -1 if self.args.features == 'MS' else 0
                        outputs = outputs[:, -self.args.pred_len:, f_dim:]
                        batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                        if use_atan:
                            loss_mse = criterion(outputs * atan_w, batch_y * atan_w)
                        else:
                            loss_mse = criterion(outputs, batch_y)

                        if self.args.model in ['TFGNet_v100', 'TFGNet_v119']:
                            log_var = complex_z[:, -self.args.pred_len:, f_dim:]
                            nll_loss = 0.5 * (log_var + (batch_y - outputs.detach()) ** 2 / torch.exp(log_var)).mean()
                            loss = loss_mse + 0.1 * nll_loss
                        elif self.args.model.startswith('TFGNet_v') and self.args.model not in ['TFGNet_v2', 'TFGNet_v3', 'TFGNet_v4', 'TFGNet_v5', 'TFGNet_v6']:
                            aux_loss = complex_z
                            loss = loss_mse + aux_loss
                        elif self.args.model == 'TFGNet_v6':
                            log_var = complex_z
                            lambda_prob = getattr(self.args, 'lambda_prob', 0.1)
                            if lambda_prob > 0:
                                nll_loss = 0.5 * (log_var + (batch_y - outputs.detach()) ** 2 / torch.exp(log_var)).mean()
                                loss = loss_mse + lambda_prob * nll_loss
                            else:
                                loss = loss_mse
                        else:
                            base_model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
                            if self.args.model.startswith('TFGNet'):
                                norm_target = base_model.revin(batch_y, 'norm')
                                base_model.revin(batch_x, 'norm')
                            else:
                                catch_model = getattr(base_model, 'catch_branch', getattr(base_model, 'catch', None))
                                norm_target = catch_model.revin_layer(batch_y, 'transform')
                            loss_freq = freq_criterion(complex_z, norm_target)
                            loss = loss_mse + self.args.auxi_lambda * loss_freq + self.args.regular_lambda * dcloss
                    else:
                        if self.args.output_attention:
                            outputs = outputs[0]
                        f_dim = -1 if self.args.features == 'MS' else 0
                        outputs = outputs[:, -self.args.pred_len:, f_dim:]
                        batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                        loss = criterion(outputs, batch_y)

                    train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                max_norm = getattr(self.args, 'max_norm', 0.0)
                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    if max_norm > 0:
                        scaler.unscale_(model_optim)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm)
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    if max_norm > 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm)
                    model_optim.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(model_optim, epoch + 1, self.args)

            # get_cka(self.args, setting, self.model, train_loader, self.device, epoch)

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        return self.model

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth'), map_location=self.device))

        # Enable diffusion correction for TFGNet_v5 during testing
        if self.args.model == 'TFGNet_v5':
            base_model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
            base_model.apply_diffusion = True

        preds = []
        trues = []
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                if 'PEMS' in self.args.data or 'Solar' in self.args.data:
                    batch_x_mark = None
                    batch_y_mark = None
                else:
                    batch_x_mark = batch_x_mark.float().to(self.device)
                    batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                        if self.args.model in ['CATCH', 'DualBranch'] or self.args.model.startswith('TFGNet'):
                            outputs = outputs[0] # CATCH 的第 0 个返回值即为预测的序列输出
                        elif self.args.output_attention:
                            outputs = outputs[0]
                else:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                    if self.args.model in ['CATCH', 'DualBranch'] or self.args.model.startswith('TFGNet'):
                        outputs = outputs[0] # CATCH 的第 0 个返回值即为预测的序列输出
                    elif self.args.output_attention:
                        outputs = outputs[0]

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()
                if test_data.scale and self.args.inverse:
                    shape = outputs.shape
                    outputs = test_data.inverse_transform(outputs.squeeze(0)).reshape(shape)
                    batch_y = test_data.inverse_transform(batch_y.squeeze(0)).reshape(shape)

                pred = outputs
                true = batch_y

                preds.append(pred)
                trues.append(true)
                if i % 20 == 0:
                    input = batch_x.detach().cpu().numpy()
                    if test_data.scale and self.args.inverse:
                        shape = input.shape
                        input = test_data.inverse_transform(input.squeeze(0)).reshape(shape)
                    gt = np.concatenate((input[0, :, -1], true[0, :, -1]), axis=0)
                    pd = np.concatenate((input[0, :, -1], pred[0, :, -1]), axis=0)
                    visual(gt, pd, os.path.join(folder_path, str(i) + '.pdf'))

        # Compute metrics - use incremental approach for large datasets to avoid OOM
        try:
            preds = np.concatenate(preds, axis=0)
            trues = np.concatenate(trues, axis=0)
            print('test shape:', preds.shape, trues.shape)

            # result save
            folder_path = './results/' + setting + '/'
            if not os.path.exists(folder_path):
                os.makedirs(folder_path)

            mae, mse, rmse, mape, mspe = metric(preds, trues)
            print('mse:{}, mae:{}'.format(mse, mae))

            np.save(folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mspe]))
            np.save(folder_path + 'pred.npy', preds)
            np.save(folder_path + 'true.npy', trues)
        except (MemoryError, np.core._exceptions._ArrayMemoryError):
            # Fallback: compute metrics incrementally without storing full arrays
            print('Large dataset detected, computing metrics incrementally...')
            total_mse = 0.0
            total_mae = 0.0
            total_samples = 0
            for p, t in zip(preds, trues):
                n = p.shape[0]
                total_mse += np.mean((p - t) ** 2) * n
                total_mae += np.mean(np.abs(p - t)) * n
                total_samples += n
            mse = total_mse / total_samples
            mae = total_mae / total_samples
            rmse = np.sqrt(mse)
            mape, mspe = 0.0, 0.0
            print('test samples:', total_samples)
            print('mse:{}, mae:{}'.format(mse, mae))

            folder_path = './results/' + setting + '/'
            if not os.path.exists(folder_path):
                os.makedirs(folder_path)
            np.save(folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mspe]))

        f = open("result_long_term_forecast.txt", 'a')
        f.write(setting + "  \n")
        f.write('mse:{}, mae:{}'.format(mse, mae))
        f.write('\n')
        f.write('\n')
        f.close()

        return


    def predict(self, setting, load=False):
        pred_data, pred_loader = self._get_data(flag='pred')

        if load:
            path = os.path.join(self.args.checkpoints, setting)
            best_model_path = path + '/' + 'checkpoint.pth'
            self.model.load_state_dict(torch.load(best_model_path))

        preds = []

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(pred_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if self.args.output_attention:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                    else:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                outputs = outputs.detach().cpu().numpy()
                if pred_data.scale and self.args.inverse:
                    shape = outputs.shape
                    outputs = pred_data.inverse_transform(outputs.squeeze(0)).reshape(shape)
                preds.append(outputs)

        preds = np.array(preds)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])

        # result save
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        np.save(folder_path + 'real_prediction.npy', preds)

        return