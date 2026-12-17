import os
import shutil
import subprocess
import numpy as np


class OpenSMILE:
    def __init__(self, root_dir, config_path):
        self.opensmile_dir = os.path.abspath(str(root_dir))
        self.opensmile_conf = os.path.abspath(str(config_path))
        self.smile_exe = os.path.join(self.opensmile_dir, "bin", "Win32", "SMILExtract_Release.exe")
        self.verify_dependencies()

    def verify_dependencies(self):
        if not os.path.exists(self.smile_exe):
            raise Exception(f"找不到可执行文件: {self.smile_exe}")
        print("✅ 成功找到 openSMILE 运行环境")

    def process(self, wav_path):
        wav_path = os.path.abspath(wav_path)

        # 使用无空格的安全临时路径
        temp_dir = r"C:\opensmile_test_temp"
        os.makedirs(temp_dir, exist_ok=True)

        temp_wav = os.path.join(temp_dir, "audio.wav")
        temp_arff = os.path.join(temp_dir, "features.arff")

        try:
            shutil.copy2(wav_path, temp_wav)

            # 执行提取命令
            command = f'"{self.smile_exe}" -I "{temp_wav}" -C "{self.opensmile_conf}" -O "{temp_arff}"'
            result = subprocess.run(command, shell=True, capture_output=True, text=True)

            if not os.path.exists(temp_arff):
                raise RuntimeError(f"提取失败。错误信息: {result.stderr}")

            # 解析 ARFF
            feats = []
            with open(temp_arff, "r", encoding="utf-8") as f:
                in_data = False
                for line in f:
                    line = line.strip()
                    if line.lower() == "@data":
                        in_data = True
                        continue

                    if in_data and line and not line.startswith("%"):
                        parts = line.split(",")
                        values = []
                        for p in parts:
                            try:
                                # 尝试转为 float，'liveturn_0' 会引发 ValueError 从而被跳过
                                values.append(float(p))
                            except ValueError:
                                pass

                        if values:
                            feats.append(values)

            if len(feats) == 0:
                raise ValueError("ARFF 文件中没有找到有效数值特征")

            feat_arr = np.array(feats, dtype=np.float32)

            # 如果是整段音频的全局特征，返回第一行即可；如果提取的是逐帧特征，则取均值+方差聚合
            if feat_arr.shape[0] > 1:
                return np.concatenate([feat_arr.mean(axis=0), feat_arr.std(axis=0)])
            return feat_arr[0]

        finally:
            # 清理临时文件
            if os.path.exists(temp_wav): os.remove(temp_wav)
            if os.path.exists(temp_arff): os.remove(temp_arff)