# FID итоговой синтетики CS2

FID: **175,63**.

Сравниваются 3000 исходных кадров рабочей базы и все 3000 композиций copy-paste. Исходные кадры выбраны из экспорта Roboflow с seed 61313. Их список совпадает с базой сохранённого запуска full/fold1/R.

Признаки: Inception V3 из torch-fidelity, слой 2048. Изображения декодируются в RGB. Масштабирование до 299×299 и нормализацию выполняет экстрактор. Кадры разного размера обрабатываются отдельными группами.

`fid_cs2_copy_3000.json` содержит результат, версии библиотек и SHA-256 входных архивов. В `image_selection.csv` записаны все использованные кадры. FID сравнивает распределения изображений; качество рамок проверяется отдельно.

Повторный расчёт из корня репозитория:

```bash
pip install -r scripts/synthetic/requirements.txt
python scripts/synthetic/fid_cs2_final.py --real inputs/cs2_roboflow_v1.zip --synthetic inputs/cs2_copy_3000.zip --output results/fid
```

На Mac с доступным ускорителем можно добавить `--device mps`, на NVIDIA GPU `--device cuda`. По умолчанию используется CPU.

[Архив результата и списки кадров на общем Диске](https://drive.google.com/drive/folders/1vaqe7B2yA52vmUmG70islszS8GAi4GjA): `CS2_FID.zip`.
