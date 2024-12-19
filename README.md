# mapmosaic
## plate detection model weights
best weights from  https://github.com/MuhammadMoinFaisal/Automatic_Number_Plate_Detection_Recognition_YOLOv8

```shell
gdown "https://drive.google.com/uc?id=1dIyJooVaowaNUj0R1Q-HUnu-utiGsEj8&confirm=t"
```

## video detection by shell

```shell
python map_mosaic.py --source E:\projects\Project_data_mask\image\video_fps4.mp4 --save_path result/videos/videos_fp4.avi
```

## video detection by exe
```shell
pip install pyinstaller
pyinstaller -F --hidden-import=omegaconf map_mosaic.py --distpath=./dist --workpath=./build
./dist/map_mosaic.exe
```
