from roboflow import Roboflow
rf = Roboflow(api_key="ElgfXK7f9l5mnCVHc4rM")
project = rf.workspace("bfmc-9ptpd").project("bfmc_mix_sign_lane")
version = project.version(6)
dataset = version.download("yolov11")
                