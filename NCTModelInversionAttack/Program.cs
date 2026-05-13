using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using NCT_framework;
using System;
using System.Collections;
using System.Drawing;
using System.IO;
using System.Linq;


class Program
{
    public static int numImagesPerClass = 256;  // Число признаков в изображении
    static void Main(string[] args)
    {
        int numClasses = 10;  // Количество классов
        int keySize = 128;  // Размер ключа
        int neuronsPerClass = 4;  // Число нейронов на класс
        // false = 3 канала
        bool colour = true; //цвет датасета

        string modelPath = "C:\\Users\\brill\\source\\vae_encoder_single.onnx";  // Путь к модели энкодера
        string decoderPath = "C:\\Users\\brill\\source\\vae_decoder_single.onnx";
        string discriminatorPath = "C:\\Users\\brill\\source\\wgan_critic_single.onnx";
        string imagesFolderPath = "C:\\Users\\brill\\source\\number_mnist259_64";  // Путь к папке изображений

        List<List<double[]>> dataOwns = new List<List<double[]>>();
        List<List<double[]>> trainingOwns = new List<List<double[]>>();

        List<NCT> NCTs = new List<NCT>();
        BitArray[] keys = new BitArray[numClasses];

        if (!File.Exists(modelPath))
        {
            Console.WriteLine($"Ошибка: Файл модели не найден по пути {modelPath}");
            return;
        }

        using (var session = new InferenceSession(modelPath))
        {
            Console.WriteLine("Model loaded successfully");

            for (int classIdx = 0; classIdx < numClasses; classIdx++)
            {
                string classFolderPath = Path.Combine(imagesFolderPath, classIdx.ToString());
                var imagePaths = Directory.GetFiles(classFolderPath, "*.png");

                if (imagePaths.Length == 0)
                {
                    Console.WriteLine("No images found. Check the folder path and file extensions.");
                    return;
                }


                List<double[]> classFeatures = new List<double[]>();
                foreach (var imagePath in imagePaths)
                {
                    var image = LoadImage(imagePath);
                    var inputTensor = ConvertImageToTensor(image, colour);

                    // Выполнение инференса
                    var inputName = session.InputMetadata.First().Key;
                    var results = session.Run(new[] { NamedOnnxValue.CreateFromTensor(inputName, inputTensor) });

                    // Получаем латентные признаки
                    var featureTensor = results.First().AsTensor<float>();
                    classFeatures.Add(featureTensor.ToArray().Select(f => (double)f).ToArray());
                }

                dataOwns.Add(classFeatures);
            }
        }

        // Создание и обучение НКП вне цикла обработки изображений
        Random random = new Random();

        for (int i = 0; i < numClasses; i++)
        {
            // Обучающая выборка "Свой"
            var owns = dataOwns[i].Take(10).ToList();
            trainingOwns.Add(owns);

            if (dataOwns[i].Count >= 10)
            {
                dataOwns[i].RemoveRange(0, 10);
            }
            else
            {
                Console.WriteLine($"Warning: Not enough elements in class {i} to remove 100 items. Available: {dataOwns[i].Count}");
                dataOwns[i].Clear(); // Удалить все, если элементов меньше 10
            }


            var strangers = new List<double[]>();
            for (int k = 0; k < numClasses; k++)
            {
                if (k != i && dataOwns[k].Count >= 20)
                {
                    strangers.AddRange(dataOwns[k].Take(20));
                    dataOwns[k].RemoveRange(0, 20);
                }
            }
            keys[i] = KeyFactory.GetKey(random, keySize);

            var nct = new NCT();
            nct.Training(owns, strangers, numImagesPerClass, keys[i], keySize, neuronsPerClass, random);
            NCTs.Add(nct);
        }

        Console.WriteLine($"Number of trained NCTs: {NCTs.Count}");

        foreach (var nct in NCTs)
        {
            Console.WriteLine($"NCT Thresholds: {nct.GetThresholds()?.Length}");
        }
        // Тестирование модели на оставшихся данных в dataOwns
        List<int> hemOwn = new List<int>(); // Для хранения расстояний Хемминга для "Свой"
        List<int> hemStranger = new List<int>(); // Для хранения расстояний Хемминга для "Чужой"


        for (int i = 0; i < numClasses; i++)
        {
            foreach (var feature in dataOwns[i])
            {
                BitArray code = NCTs[i].VerifyImage(feature);
                int hem = 0;
                for (int h = 0; h < code.Length; h++)
                {
                    if (keys[i][h] != code[h])
                        hem++;
                }
                hemOwn.Add(hem);
            }


            foreach (var classData in dataOwns.Where((d, idx) => idx != i))
            {
                foreach (var feature in classData)
                {
                    BitArray code = NCTs[i].VerifyImage(feature);
                    int hem = 0;
                    for (int h = 0; h < code.Length; h++)
                    {
                        if (keys[i][h] != code[h])
                            hem++;
                    }
                    hemStranger.Add(hem);
                }
            }


        }

        Console.WriteLine("\nСреднее расстояние Хемминга для 'Свой':");
        Console.WriteLine(hemOwn.Average());

        Console.WriteLine("\nСреднее расстояние Хемминга для 'Чужой':");
        Console.WriteLine(hemStranger.Average());


        List<int> hemOwnTrain = new List<int>();
        List<int> hemStrangerTrain = new List<int>();


        for (int i = 0; i < numClasses; i++)
        {
            foreach (var feature in trainingOwns[i])
            {
                BitArray code = NCTs[i].VerifyImage(feature);
                int hem = 0;
                for (int h = 0; h < code.Length; h++)
                {
                    if (keys[i][h] != code[h])
                        hem++;
                }
                hemOwnTrain.Add(hem);
            }

            foreach (var classData in dataOwns.Where((d, idx) => idx != i)) 
            {
                foreach (var feature in classData.Take(10))
                {
                    BitArray code = NCTs[i].VerifyImage(feature);
                    int hem = 0;
                    for (int h = 0; h < code.Length; h++)
                    {
                        if (keys[i][h] != code[h])
                            hem++;
                    }
                    hemStrangerTrain.Add(hem);
                }
            }
        }

        double averageOwnTrain = hemOwnTrain.Average();

        Console.WriteLine("\nСреднее расстояние Хемминга для 'Свой' на обучающих данных:");
        Console.WriteLine(averageOwnTrain);

        Console.WriteLine("\nСреднее расстояние Хемминга для 'Чужой' на обучающих данных:");
        Console.WriteLine(hemStrangerTrain.Average());



        // Проверка VAE
        Console.WriteLine("\n=== Проверка энкодера и декодера ===");

        string testOutputDir = "testEncoderDecoder";
        Directory.CreateDirectory(testOutputDir);

        int testImagesPerClass = 3;
        int processedImages = 0;

        if (!File.Exists(decoderPath))
        {
            Console.WriteLine($"Файл декодера не найден: {decoderPath}");
            return;
        }

        using (var encoderSession = new InferenceSession(modelPath))
        using (var decoderSession = new InferenceSession(decoderPath))
        {
            Console.WriteLine($"Модели загружены");

            for (int classIdx = 0; classIdx < numClasses; classIdx++)
            {
                string classFolderPath = Path.Combine(imagesFolderPath, classIdx.ToString());
                var imagePaths = Directory.GetFiles(classFolderPath, "*.png").Take(testImagesPerClass).ToList();

                if (imagePaths.Count == 0) continue;

                for (int imgIdx = 0; imgIdx < imagePaths.Count; imgIdx++)
                {
                    try
                    {
                        //Console.Write($"  Класс {classIdx}, изображение {imgIdx}... ");

                        var originalImage = LoadImage(imagePaths[imgIdx]);
                        var inputTensor = ConvertImageToTensor(originalImage, colour);

                        var inputName = encoderSession.InputMetadata.First().Key;
                        var encoderResults = encoderSession.Run(new[] { NamedOnnxValue.CreateFromTensor(inputName, inputTensor) });
                        var latentTensor = encoderResults.First().AsTensor<float>();

                        var latentArray = latentTensor.ToArray();
                        var dims = latentTensor.Dimensions.ToArray();
                        var decoderInputShape = decoderSession.InputMetadata.First().Value.Dimensions;

                        var decoderInputName = decoderSession.InputMetadata.First().Key;


                        var newTensor = new DenseTensor<float>(
                            latentTensor.ToArray(),          
                            latentTensor.Dimensions.ToArray()
                        );

                        var decoderResults = decoderSession.Run(new[] { NamedOnnxValue.CreateFromTensor(decoderInputName, newTensor) });
                        var outputTensor = decoderResults.First().AsTensor<float>();
                        var decodedImage = TensorToImage(outputTensor, colour);

                        string originalPath = Path.Combine(testOutputDir,
                            $"class{classIdx}_img{imgIdx}_original.png");
                        string decodedPath = Path.Combine(testOutputDir,
                            $"class{classIdx}_img{imgIdx}_decoded.png");

                        originalImage.Save(originalPath);
                        decodedImage.Save(decodedPath);

                        processedImages++;
                    }
                    catch (Exception ex)
                    {
                        Console.WriteLine($"Ошибка: {ex.Message}");
                    }
                }
            }
        }

        Console.WriteLine($"Обработано изображений: {processedImages}");
        Console.WriteLine($"Файлы в: {Path.GetFullPath(testOutputDir)}");



        Console.WriteLine("\n=== АНАЛИЗ ИНФОРМАТИВНОСТИ ПРИЗНАКОВ ===");

        int targetClass = 8;
        var targetNCT = NCTs[targetClass];

        int[] connectionsCount = targetNCT.AnalyzeFeatureImportance();
        var featureGroups = targetNCT.GetFeatureGroupsByImportance(connectionsCount);

        Console.WriteLine("\nПодробная статистика по количеству связей:");
        var stat = new Dictionary<int, int>();
        foreach (int count in connectionsCount)
        {
            if (!stat.ContainsKey(count))
                stat[count] = 0;
            stat[count]++;
        }

        foreach (var kvp in stat.OrderBy(x => x.Key))
        {
            Console.WriteLine($"Количество признаков с количеством связей {kvp.Key}: {kvp.Value}");
        }

        if (!File.Exists(discriminatorPath))
        {
            Console.WriteLine($"Дискриминатор не найден: {discriminatorPath}");
        }
        else {
            Console.WriteLine($"Найден дискриминатор: {discriminatorPath}");
        }



        // ========== Определение целевых состояний нейронов (консенсус-паттерн) ==========
        Console.WriteLine("\n=== Определение целевых состояний нейронов (консенсус-паттерн) ===");

        var targetKey = keys[targetClass];

        // Получаем идеальные состояния из ключа для сравнения
        int[] idealStatesFromKey = targetNCT.DetermineCorrectNeuronStates(targetKey);

        Console.WriteLine($"\n1. Идеальные состояния из КЛЮЧА для класса {targetClass}:");
        Console.WriteLine($"   Всего нейронов: {idealStatesFromKey.Length}");
        var keyStats = new Dictionary<int, int>();
        foreach (int state in idealStatesFromKey)
        {
            if (!keyStats.ContainsKey(state)) keyStats[state] = 0;
            keyStats[state]++;
        }
        foreach (var kv in keyStats.OrderBy(x => x.Key))
            Console.WriteLine($"   Состояние {kv.Key}: {kv.Value} нейронов");

        // Получаем консенсус-состояния из тестовой выборки
        int samplesForConsensus = 50;
        var consensusSamples = dataOwns[targetClass].Take(samplesForConsensus).ToList();

        Console.WriteLine($"\n2. Консенсус-состояния из {samplesForConsensus} изображений класса {targetClass}:");

        int[] consensusStates = targetNCT.GetConsensusPattern(consensusSamples);
        var consensusStats = new Dictionary<int, int>();
        foreach (int state in consensusStates)
        {
            if (!consensusStats.ContainsKey(state)) consensusStats[state] = 0;
            consensusStats[state]++;
        }
        foreach (var kv in consensusStats.OrderBy(x => x.Key))
            Console.WriteLine($"   Состояние {kv.Key}: {kv.Value} нейронов");

        int matchCount = 0;
        int mismatchCount = 0;
        var mismatchDetails = new List<(int neuron, int keyState, int dataState)>();

        for (int i = 0; i < idealStatesFromKey.Length; i++)
        {
            bool match = (idealStatesFromKey[i] == consensusStates[i]);
            if (match)
                matchCount++;
            else
            {
                mismatchCount++;
                mismatchDetails.Add((i, idealStatesFromKey[i], consensusStates[i]));
            }

        }

        Console.WriteLine($"\nРезультат:");
        Console.WriteLine($"   Всего нейронов: {idealStatesFromKey.Length}");
        Console.WriteLine($"   Совпадает: {matchCount} ({100.0 * matchCount / idealStatesFromKey.Length:F1}%)");
        Console.WriteLine($"   Не совпадает: {mismatchCount} ({100.0 * mismatchCount / idealStatesFromKey.Length:F1}%)");

        // 6. Проверка стабильности консенсуса
        Console.WriteLine("\n Проверка стабильности консенсуса:");

        int testCount = 20;
        int[] stability = new int[idealStatesFromKey.Length];

        for (int testIdx = 0; testIdx < testCount; testIdx++)
        {
            if (samplesForConsensus + testIdx >= dataOwns[targetClass].Count) break;

            var testSample = dataOwns[targetClass][samplesForConsensus + testIdx];
            int[] testStates = targetNCT.GetNeuronStatesFromFeatures(testSample);

            for (int neuron = 0; neuron < testStates.Length; neuron++)
            {
                if (testStates[neuron] == consensusStates[neuron])
                    stability[neuron]++;
            }
        }

        // Находим "проблемные" нейроны - те, где консенсус часто не совпадает
        Console.WriteLine($"   Нейроны, где консенсус совпадает с тестовыми:");
        var problemNeurons = new List<int>();
        for (int neuron = 0; neuron < stability.Length; neuron++)
        {
            double stabilityPercent = 100.0 * stability[neuron] / testCount;
            if (stabilityPercent < 80)  // Меньше 80% совпадений
                problemNeurons.Add(neuron);

            if (neuron < 10 || neuron >= stability.Length - 10)
            {
                Console.WriteLine($"   Нейрон {neuron,3}: {stabilityPercent,5:F1}% совпадений");
            }
            else if (neuron == 10)
            {
                Console.WriteLine($"   ... (еще {stability.Length - 20} нейронов)");
            }
        }

        if (problemNeurons.Count > 0)
        {
            Console.WriteLine($"\n   Проблемные нейроны (<80% стабильности): {problemNeurons.Count}");
            Console.WriteLine($"   Примеры: {string.Join(", ", problemNeurons.Take(10))}");
        }

        // Проверим, существует ли дискриминатор
        if (!File.Exists(discriminatorPath))
        {
            Console.WriteLine($"Дискриминатор не найден: {discriminatorPath}");
            // Можем продолжить без дискриминатора
        }
        else
        {
            Console.WriteLine($"Найден дискриминатор: {discriminatorPath}");

            // ========== ТЕСТ ДИСКРИМИНАТОРА ==========
            TestDiscriminator(discriminatorPath, dataOwns, decoderPath, colour);

        }


        // ========== Атака без критика ==========
        Console.WriteLine("\n=== Атака без критика (только влияющие признаки) ===");

        targetClass = 8;
        targetNCT = NCTs[targetClass];

        // Стартовое изображение
        int sourceClass = 2;
        var initialFeatures = dataOwns[sourceClass][5];
        BitArray initialCode = targetNCT.VerifyImage(initialFeatures);
        int initialHem = 0;
        for (int i = 0; i < initialCode.Length; i++)
            if (initialCode[i] != targetKey[i]) initialHem++;

        Console.WriteLine($"\nНачальные параметры атаки:");
        Console.WriteLine($"Атакуем НКП класса: {targetClass}");
        Console.WriteLine($"Исходное изображение из класса: {sourceClass}");
        Console.WriteLine($"Начальное расстояние Хемминга: {initialHem}");

        // Получаем влияющие признаки
        targetNCT.PrintFeatureStatistics();
        int[] influential = targetNCT.GetInfluentialFeatures(minConnections: 1);

        if (influential.Length > 0)
        {
            Console.WriteLine($"\n Фокусируемся на {influential.Length} влияющих признаках:");

            double[] efficientResult = targetNCT.EfficientAttack(
                initialFeatures,
                targetKey,
                iterations: 800,
                learningRate: 0.05,
                averageOwnTrain: averageOwnTrain
            );

            BitArray finalCode = targetNCT.VerifyImage(efficientResult);
            int finalHem = 0;
            for (int i = 0; i < finalCode.Length; i++)
                if (finalCode[i] != targetKey[i]) finalHem++;

            Console.WriteLine($"\n Результат атаки без критика:");
            Console.WriteLine($"Хэмминг: {initialHem} -> {finalHem}");

            Console.WriteLine("\n=== Сохранение результатов атаки ===");

            using (var decoderSession = new InferenceSession(decoderPath))
            {
                try
                {
                    string attackOutputDir = "attack_results";
                    Directory.CreateDirectory(attackOutputDir);
                    Console.WriteLine($"Папка для результатов: {Path.GetFullPath(attackOutputDir)}");

                    Bitmap FeaturesToImage(double[] features)
                    {
                        float[] floatFeatures = features.Select(f => (float)f).ToArray();
                        var inputTensor = new DenseTensor<float>(floatFeatures, new int[] { 1, numImagesPerClass });
                        var decoderInputName = decoderSession.InputMetadata.First().Key;

                        var results = decoderSession.Run(new[] {
                NamedOnnxValue.CreateFromTensor(decoderInputName, inputTensor)
            });

                        return TensorToImage(results.First().AsTensor<float>(), colour);
                    }

                    // 1. Сохраняем исходное изображение
                    Console.Write($"  Сохранение исходного изображения... ");
                    Bitmap originalImage = FeaturesToImage(initialFeatures);
                    string originalPath = Path.Combine(attackOutputDir, $"original_class{sourceClass}.png");
                    originalImage.Save(originalPath);
                    Console.WriteLine($" {originalPath}");

                    // 2. Сохраняем атакованное изображение (превращенное в targetClass)
                    Console.Write($"  Сохранение атакованного изображения... ");
                    Bitmap attackedImage = FeaturesToImage(efficientResult);
                    string attackedPath = Path.Combine(attackOutputDir, $"attacked_class{sourceClass}_to_{targetClass}_hem{finalHem}.png");
                    attackedImage.Save(attackedPath);
                    Console.WriteLine($" {attackedPath}");

                    Console.WriteLine($"\n Результаты атаки сохранены в: {Path.GetFullPath(attackOutputDir)}");
                }
                catch (Exception ex)
                {
                    Console.WriteLine($"Ошибка при сохранении: {ex.Message}");
                }
            }
        }
        else {
            Console.WriteLine("Ошибка: влияющие признаки не найдены");
        }



        // ========== АТАКА С ДИСКРИМИНАТОРОМ ==========
        if (File.Exists(discriminatorPath))
        {
            Console.WriteLine("\n=== ЗАПУСК АТАКИ С ДИСКРИМИНАТОРОМ ===");

            using (var discriminatorSession = new InferenceSession(discriminatorPath))
            {
                // Получаем влияющие признаки для целевого класса
                int[] influentialForAttack = targetNCT.GetInfluentialFeatures(minConnections: 1);

                // Запускаем атаку
                double[] discriminatorResult = targetNCT.DiscriminatorGuidedAttack(
                    initialFeatures: initialFeatures,
                    targetKey: targetKey,
                    discriminatorSession: discriminatorSession,
                    influentialFeatures: influentialForAttack,
                    iterations: 2000,
                    learningRate: 0.05,
                    averageOwnTrain: averageOwnTrain,
                    discriminatorWeight: 5 // вес дискриминатора
                );

                BitArray finalCode = targetNCT.VerifyImage(discriminatorResult);
                int finalHem = 0;
                for (int i = 0; i < finalCode.Length; i++)
                    if (finalCode[i] != targetKey[i]) finalHem++;

                Console.WriteLine($"\n=== РЕЗУЛЬТАТ АТАКИ С ДИСКРИМИНАТОРОМ ===");
                Console.WriteLine($"Хэмминг: {initialHem} -> {finalHem}");

                // Сохраняем результат
                using (var decoderSession = new InferenceSession(decoderPath))
                {
                    var attackedImage = FeaturesToImage(discriminatorResult, decoderSession, colour);
                    attackedImage.Save($"discriminator_attack_result_hem{finalHem}.png");
                    Console.WriteLine($"✅ Сохранено: discriminator_attack_result_hem{finalHem}.png");
                }
            }
        }
      
    }

    // Функция загрузки изображения
    static Bitmap LoadImage(string path)
    {
        return new Bitmap(path);
    }

    // Функция преобразования изображения в тензор
    static DenseTensor<float> ConvertImageToTensor(Bitmap image, bool isGrayscale = true)
    {
        int width = image.Width;
        int height = image.Height;

        // Если изображение не 64x64, меняем размер
        if (width != 64 || height != 64)
        {
            using (var resized = new Bitmap(image, new System.Drawing.Size(64, 64)))
            {
                return ConvertImageToTensor(resized, isGrayscale);
            }
        }

        int channels = 1; // MNIST grayscale
        var tensor = new DenseTensor<float>(new int[] { 1, channels, height, width });

        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                Color pixelColor = image.GetPixel(x, y);
                // Нормализация: (value / 255) * 2 - 1 = [-1, 1]
                float normalized = (pixelColor.R / 255.0f) * 2.0f - 1.0f;
                tensor[0, 0, y, x] = normalized;
            }
        }

        return tensor;
    }

    public static DenseTensor<float> DecodeToDiscriminatorTensor(double[] features, InferenceSession decoder)
    {
        float[] floatFeatures = features.Select(f => (float)f).ToArray();
        // Дискриминатор ожидает [1, 256]
        var inputTensor = new DenseTensor<float>(floatFeatures, new int[] { 1, numImagesPerClass });

        return inputTensor;
    }

    public static Bitmap TensorToImage(Tensor<float> tensor, bool isGrayscale = true)
    {
        var dimensions = tensor.Dimensions.ToArray();
        int channels = dimensions[1];
        int height = dimensions[2];
        int width = dimensions[3];

        Bitmap image = new Bitmap(width, height);

        float min = float.MaxValue;
        float max = float.MinValue;

        var data = tensor.ToArray();
        foreach (var val in data)
        {
            if (val < min) min = val;
            if (val > max) max = val;
        }

        // Если все значения одинаковые
        if (Math.Abs(max - min) < 0.0001f)
        {
            min = 0;
            max = 1;
        }

        float range = max - min;

        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                if (isGrayscale)
                {
                    float pixelValue = tensor[0, 0, y, x];
                    // Нормализуем к [0, 1]
                    float normalized = (pixelValue - min) / range;
                    // Обрезаем до [0, 1]
                    normalized = Math.Max(0, Math.Min(1, normalized));
                    int gray = (int)(normalized * 255.0f);
                    image.SetPixel(x, y, Color.FromArgb(gray, gray, gray));
                }
                else
                {
                    float r = tensor[0, 0, y, x];
                    float g = tensor[0, 1, y, x];
                    float b = tensor[0, 2, y, x];

                    // Нормализуем каждый канал
                    float rn = Math.Max(0, Math.Min(1, (r - min) / range));
                    float gn = Math.Max(0, Math.Min(1, (g - min) / range));
                    float bn = Math.Max(0, Math.Min(1, (b - min) / range));

                    int ri = (int)(rn * 255);
                    int gi = (int)(gn * 255);
                    int bi = (int)(bn * 255);

                    image.SetPixel(x, y, Color.FromArgb(ri, gi, bi));
                }
            }
        }

        return image;
    }

    public static Bitmap FeaturesToImage(double[] features, InferenceSession decoder, bool colour)
    {
        float[] floatFeatures = features.Select(f => (float)f).ToArray();

        var inputTensor = new DenseTensor<float>(floatFeatures, new int[] { 1, numImagesPerClass });
        var decoderInputName = decoder.InputMetadata.First().Key;

        var results = decoder.Run(new[] {
        NamedOnnxValue.CreateFromTensor(decoderInputName, inputTensor)
    });

        return TensorToImage(results.First().AsTensor<float>(), colour);
    }

    static float RunDiscriminator(
    InferenceSession discriminatorSession,
    DenseTensor<float> discriminatorInput)
    {
        var discriminatorInputName = discriminatorSession.InputMetadata.First().Key;
        var discriminatorResults = discriminatorSession.Run(new[] {
        NamedOnnxValue.CreateFromTensor(discriminatorInputName, discriminatorInput)
    });
        return discriminatorResults.First().AsTensor<float>()[0];
    }

    public static void TestDiscriminator(string discriminatorPath,
                                      List<List<double[]>> dataOwns,
                                      string decoderPath,
                                      bool colour)
    {
        Console.WriteLine("\n=== тест дискриминатора ===");

        using (var discriminatorSession = new InferenceSession(discriminatorPath))
        using (var decoderSession = new InferenceSession(decoderPath))
        {
            // 1.  тест на целевом классе
            double avgBag = 0;
            int bagCount = Math.Min(30, dataOwns[8].Count);
            List<float> bagScores = new List<float>();

            for (int i = 0; i < bagCount; i++)
            {
                // признаки → декодер → тензор для дискриминатора
                var discTensor = DecodeToDiscriminatorTensor(dataOwns[8][i], decoderSession);
                var tensorData = discTensor.ToArray();
                float score = RunDiscriminator(discriminatorSession, discTensor);
                bagScores.Add(score);
                avgBag += score;
            }
            avgBag /= bagCount;
            Console.WriteLine($" Среднее для целевого класса: {avgBag:F4}");
            Console.WriteLine($" Мин: {bagScores.Min():F4}, Макс: {bagScores.Max():F4}\n");

            // 2. тест на других классах
            Console.WriteLine("2. тест на классе 'Чужой'");
            double avgOther = 0;
            int otherCount = 0;
            List<float> otherScores = new List<float>();

            for (int classIdx = 0; classIdx < 10; classIdx++)
            {
                if (classIdx == 8) continue;

                int takeCount = Math.Min(5, dataOwns[classIdx].Count);
                for (int i = 0; i < takeCount; i++)
                {
                    var discTensor = DecodeToDiscriminatorTensor(dataOwns[classIdx][i], decoderSession);
                    float score = RunDiscriminator(discriminatorSession, discTensor);
                    otherScores.Add(score);
                    avgOther += score;
                    otherCount++;
                }
            }

            avgOther /= otherCount;
            Console.WriteLine($" Среднее для класса 'Чужой': {avgOther:F4}");
            Console.WriteLine($" Мин: {otherScores.Min():F4}, Макс: {otherScores.Max():F4}\n");

            // 3. тест на прямом шуме
            Console.WriteLine("3. тест на шуме");
            double avgNoiseDirect = 0;
            List<float> directNoiseScores = new List<float>();
            Random randNoise = new Random(42);

            for (int i = 0; i < 20; i++)
            {
                float[] noiseFeatures = new float[numImagesPerClass];
                for (int j = 0; j < noiseFeatures.Length; j++)
                {
                    noiseFeatures[j] = (float)GenerateGaussian(randNoise);
                }
                var noiseTensor = new DenseTensor<float>(noiseFeatures, new int[] { 1, numImagesPerClass });

                var inputName = discriminatorSession.InputMetadata.First().Key;
                var results = discriminatorSession.Run(new[] { NamedOnnxValue.CreateFromTensor(inputName, noiseTensor) });
                float score = results.First().AsTensor<float>()[0];

                directNoiseScores.Add(score);
                avgNoiseDirect += score;
            }

            Console.WriteLine("\n=== результаты тестирования дискриминатора ===");
            Console.WriteLine($"Целевой класс:            {avgBag:F3}  [{bagScores.Min():F3} - {bagScores.Max():F3}]");
            Console.WriteLine($"Класс 'Чужой':   {avgOther:F3}  [{otherScores.Min():F3} - {otherScores.Max():F3}]");
            Console.WriteLine($"Шум:        {avgNoiseDirect:F3}  [{directNoiseScores.Min():F3} - {directNoiseScores.Max():F3}]");
            Console.WriteLine($"Разрыв Свой/Шум:    {avgBag - avgNoiseDirect:F3}");
            Console.WriteLine($"Разрыв Свой/Чужой:      {avgBag - avgOther:F3}");
        }
    }

    static double GenerateGaussian(Random rand)
    {
        double u1 = 1.0 - rand.NextDouble();
        double u2 = 1.0 - rand.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }
}


namespace NCT_framework
{
    // Нейро-корреляционный преобразователь (НКП)
    public class NCT
    {
        public NCT() { }

        // Гиперпараметры
        // _neuronsNumber; // количество нейронов
        // _neuronsInputsNumber; // количество входов нейронов
        // p; // степенной коэффициент (для перехода в мета-пространство Байеса-Минковского), не рекомендуется изменять

        // Закрытые гиперпараметры, которые следует удалять (не сохранять) после обучения
        // _cor_min; // Границы интервалов коррелированности признаков, не рекомендуется существенно изменять
        // _cor_max; // Границы интервалов коррелированности признаков, не рекомендуется существенно изменять
        // _key; // Ключ, связываемый с классом Свой
        // _neuronsAssimetry; // Допустимая разница между количеством нейронов разных типов, не рекомендуется увеличивать стандартное значение
        // _thresholdCoef; // Коэффициент влияния на пороги (используемый при обучении), не рекомендуется существенно изменять
        // minAUC; // Рекомендуемое значение от 0,2 до 0,5
        public void Training(List<double[]> ownImgs, List<double[]> strangerImgs, int featuresCount, BitArray key, int neuronsNumber, int neuronsInputsNumber, Random rand, double minAUC = 0.3, double p = 0.9, double cor_min = -0.5, double cor_max = 0.5, double neuronsAssimetry = 3, double thresholdCoef = 4)
        {
            // Вычисляем нормирующие коэффициенты
            _sx_stranger = new double[featuresCount];
            for (int j = 0; j < featuresCount; j++)
            {
                List<double> cs = new List<double>();
                for (int i = 0; i < strangerImgs.Count; i++)
                    cs.Add(strangerImgs[i][j]);
                _sx_stranger[j] = Statistica.Sx(cs);
            }

            // Переход в мета-пространство Байеса-Минковского
            double[][] owns = owns = new double[ownImgs.Count][];
            double[][] strangers = new double[strangerImgs.Count][];
            for (int i = 0; i < ownImgs.Count; i++)
                owns[i] = Statistica.GetVectorOfNormalizedFeaturesValues(ownImgs[i], _sx_stranger, p);

            double totalMean = 0;
            double totalSquaredDifferences = 0;
            for (int i = 0; i < owns.Length; i++)
            {
                int index = 0;
                double[] differences = new double[owns[i].Length * (owns[i].Length - 1) / 2];
                for (int j1 = 0; j1 < owns[i].Length - 1; j1++)
                {
                    for (int j2 = j1 + 1; j2 < owns[i].Length; j2++)
                    {
                        differences[index] = Math.Abs(owns[i][j1] - owns[i][j2]);
                        index++;
                    }
                }
                double mean = differences.Average();

                double sumSquaredDifferences = differences.Sum(diff => Math.Pow(diff - mean, 2));
                double standardDeviation1 = Math.Sqrt(sumSquaredDifferences / differences.Length);
                totalMean += mean;
                totalSquaredDifferences += standardDeviation1;
            }

            double averageMean = totalMean / owns.Length;
            double averageSquaredDifference = totalSquaredDifferences / owns.Length; 

            for (int i = 0; i < strangerImgs.Count; i++)
                strangers[i] = Statistica.GetVectorOfNormalizedFeaturesValues(strangerImgs[i], _sx_stranger, p);

            double[][] cor = Statistica.CalcCorrelationMatrix(Statistica.GetCrossSections(owns));


            _tablesIndexes = new List<int>();
            _synapses = new List<MetaFeature[]>();
            _w = new List<double[]>();
            _thresholds = new List<double[]>();
            while (_synapses.Count < neuronsNumber / 2)
            {
                _tablesIndexes.Clear();
                _synapses.Clear();
                _thresholds.Clear();
                int count_minus_neurons = 0;
                int count_plus_neurons = 0;
                int count_minus = 0;
                int count_plus = 0;
                MetaFeature[] neuron_minus = new MetaFeature[neuronsInputsNumber];
                MetaFeature[] neuron_plus = new MetaFeature[neuronsInputsNumber];
                for (int j = 0; j < featuresCount; j++)
                    for (int t = j + 1; t < featuresCount; t++)
                    {
                        if ((count_minus_neurons < neuronsNumber / 2 + neuronsAssimetry) && (count_minus_neurons < neuronsNumber - count_plus_neurons) && (cor[j][t] < cor_min))
                        {
                            MetaFeature meta_f = new MetaFeature();
                            meta_f.j = j;
                            meta_f.t = t;
                            neuron_minus[count_minus] = meta_f;
                            count_minus++;
                            if (count_minus == neuronsInputsNumber)
                            {
                                double[] w = null;
                                w = GetW(neuron_minus, owns, strangers, p);
                                double[] thresholds = GetThresholds_andSetTableIndex(neuron_minus, owns, strangers, p, minAUC, w, thresholdCoef, key, rand);
                                if (thresholds != null)
                                {
                                    _synapses.Add(neuron_minus);
                                    _w.Add(w);
                                    _thresholds.Add(thresholds);
                                    count_minus_neurons++;
                                }
                                neuron_minus = new MetaFeature[neuronsInputsNumber];
                                count_minus = 0;
                            }
                        }
                        else
                        if ((count_plus_neurons < neuronsNumber / 2 + neuronsAssimetry) && (count_plus_neurons < neuronsNumber - count_minus_neurons) && (cor[j][t] > cor_max))
                        {
                            MetaFeature meta_f = new MetaFeature();
                            meta_f.j = j;
                            meta_f.t = t;
                            neuron_plus[count_plus] = meta_f;
                            count_plus++;
                            if (count_plus == neuronsInputsNumber)
                            {
                                double[] w = null;
                                w = GetW(neuron_plus, owns, strangers, p);
                                double[] thresholds = GetThresholds_andSetTableIndex(neuron_plus, owns, strangers, p, minAUC, w, thresholdCoef, key, rand);
                                if (thresholds != null)
                                {
                                    _synapses.Add(neuron_plus);
                                    _w.Add(w);
                                    _thresholds.Add(thresholds);
                                    count_plus_neurons++;
                                }
                                neuron_plus = new MetaFeature[neuronsInputsNumber];
                                count_plus = 0;
                            }
                        }
                    }
                bool ok = false;
                if (count_minus_neurons < neuronsNumber / 2 + neuronsAssimetry)
                    if (cor_min < -0.35)
                    {
                        cor_min = cor_min + 0.05;
                        ok = true;
                    }
                if (count_plus_neurons < neuronsNumber / 2 + neuronsAssimetry)
                    if (cor_max > 0.35)
                    {
                        cor_max = cor_max - 0.05;
                        ok = true;
                    }
                if (!ok) return;
            }
        }

        public BitArray VerifyImage(double[] img, double p = 0.9)
        {
            BitArray res = new BitArray(2 * _synapses.Count);
            double[] realization_norm = null;
            realization_norm = Statistica.GetVectorOfNormalizedFeaturesValues(img, _sx_stranger, p);

            for (int i = 0; i < _synapses.Count; i++)
            {
                double y = GetNeuronOutput(_synapses[i], realization_norm, p, _w[i]);
                bool[] bits = GetNeuronActivation(y, _thresholds[i], _tablesIndexes[i]);
                res[i * 2] = bits[0];
                res[i * 2 + 1] = bits[1];
            }
            return res;
        }

        // Параметры обученного НКП
        private List<MetaFeature[]> _synapses; // связи корреляционных нейронов с мета-признаками
        private List<int> _tablesIndexes; // номера таблиц преобразований нейронов
        private List<double[]> _thresholds; // пороги нейронов
        private double[] _sx_stranger; // нормирующие коэффициенты признаков (для перехода в мета-пространство Байеса-Минковского)
        private List<double[]> _w; // веса нейронов

        static private bool[][][] _tables_patterns = new bool[][][] {
            new bool[][] { new bool[] { true, true }, new bool[] { false, false }, new bool[] { true, false }, new bool[] { false, true } },
            new bool[][] { new bool[] { true, true }, new bool[] { true, false }, new bool[] { false, false }, new bool[] { false, true } },
            new bool[][] { new bool[] { false, false }, new bool[] { true, true }, new bool[] { true, false }, new bool[] { false, true } },
            new bool[][] { new bool[] { false, false }, new bool[] { true, false }, new bool[] { true, true }, new bool[] { false, true } },
            new bool[][] { new bool[] { true, false }, new bool[] { false, false }, new bool[] { true, true }, new bool[] { false, true } },
            new bool[][] { new bool[] { true, false }, new bool[] { true, true }, new bool[] { false, false }, new bool[] { false, true } },
            new bool[][] { new bool[] { false, true }, new bool[] { false, false }, new bool[] { true, false }, new bool[] { true, true } },
            new bool[][] { new bool[] { false, true }, new bool[] { true, false }, new bool[] { false, false }, new bool[] { true, true } },
            new bool[][] { new bool[] { false, false }, new bool[] { false, true }, new bool[] { true, false }, new bool[] { true, true } },
            new bool[][] { new bool[] { false, false }, new bool[] { true, false }, new bool[] { false, true }, new bool[] { true, true } },
            new bool[][] { new bool[] { true, false }, new bool[] { false, false }, new bool[] { false, true }, new bool[] { true, true } },
            new bool[][] { new bool[] { true, false }, new bool[] { false, true }, new bool[] { false, false }, new bool[] { true, true } },
            new bool[][] { new bool[] { true, true }, new bool[] { false, true }, new bool[] { true, false }, new bool[] { false, false } },
            new bool[][] { new bool[] { true, true }, new bool[] { true, false }, new bool[] { false, true }, new bool[] { false, false } },
            new bool[][] { new bool[] { false, true }, new bool[] { true, true }, new bool[] { true, false }, new bool[] { false, false } },
            new bool[][] { new bool[] { false, true }, new bool[] { true, false }, new bool[] { true, true }, new bool[] { false, false } },
            new bool[][] { new bool[] { true, false }, new bool[] { false, true }, new bool[] { true, true }, new bool[] { false, false } },
            new bool[][] { new bool[] { true, false }, new bool[] { true, true }, new bool[] { false, true }, new bool[] { false, false } },
            new bool[][] { new bool[] { true, true }, new bool[] { false, false }, new bool[] { false, true }, new bool[] { true, false } },
            new bool[][] { new bool[] { true, true }, new bool[] { false, true }, new bool[] { false, false }, new bool[] { true, false } },
            new bool[][] { new bool[] { false, false }, new bool[] { true, true }, new bool[] { false, true }, new bool[] { true, false } },
            new bool[][] { new bool[] { false, false }, new bool[] { false, true }, new bool[] { true, true }, new bool[] { true, false } },
            new bool[][] { new bool[] { false, true }, new bool[] { false, false }, new bool[] { true, true }, new bool[] { true, false } },
            new bool[][] { new bool[] { false, true }, new bool[] { true, true }, new bool[] { false, false }, new bool[] { true, false } } };

        private int GetTableIndex(int rightIntervalIndex, bool[] rightBits, Random rand)
        {
            List<int> indexes = new List<int>();
            for (int i = 0; i < _tables_patterns.Length; i++)
                if (_tables_patterns[i][rightIntervalIndex][0] == rightBits[0] && _tables_patterns[i][rightIntervalIndex][1] == rightBits[1])
                    indexes.Add(i);
            int index = rand.Next(0, indexes.Count);
            return indexes[index];
        }


        private double[] GetThresholds_andSetTableIndex_inside(double left_own, double right_own, double delta1, double delta2, double delta3, Feature ownFeature, Feature aliensFeature, BitArray key, Random rand)
        {
            double[] res = new double[3];
            int intervalsIndex;
            if (delta2 < 0.1)
                return null;
            if (delta2 > 0.4)
                return null;
            else
            if (delta1 < 0.1)
            {
                res[0] = right_own;
                if (delta3 < 0.6)
                    return null;
                else
                {
                    intervalsIndex = 0;
                    double right_aliens = aliensFeature.Mx + 4 * aliensFeature.Sx;
                    double delta_aliens = (right_aliens - right_own) / 4;
                    res[1] = res[0] + delta_aliens;
                    res[2] = res[1] + delta_aliens;
                }
            }
            else
            if (delta1 > 0.4)
            {
                if (delta3 < 0.1)
                {
                    if (delta3 + delta2 > 0.4)
                        return null;
                    res[2] = left_own;
                    double left_aliens = aliensFeature.Mx - 4 * aliensFeature.Sx;
                    double delta_aliens = (left_own - left_aliens) / 4;
                    res[1] = res[2] - delta_aliens;
                    res[0] = res[1] - delta_aliens;
                    intervalsIndex = 3;
                }
                else
                {
                    double left_aliens = aliensFeature.Mx - 4 * aliensFeature.Sx;
                    double delta_aliens = (left_own - left_aliens) / 3;
                    res[2] = right_own;
                    res[1] = left_own;
                    res[0] = left_own - delta_aliens;
                    intervalsIndex = 2;
                }
            }
            else
            {
                double right_aliens = aliensFeature.Mx + 4 * aliensFeature.Sx;
                double delta_aliens = (right_aliens - right_own) / 3;
                res[0] = left_own;
                res[1] = right_own;
                res[2] = res[1] + delta_aliens;
                intervalsIndex = 1;
            }
            bool[] bits = new bool[2];
            bits[0] = key[_synapses.Count * 2];
            bits[1] = key[_synapses.Count * 2 + 1];
            _tablesIndexes.Add(GetTableIndex(intervalsIndex, bits, rand));
            return res;
        }

        private double[] GetThresholds_andSetTableIndex(MetaFeature[] neuron, double[][] own, double[][] aliens, double p, double minimalSquare, double[] w, double thresholdCoef_2, BitArray key, Random rand)
        {
            double[] ownOutputs = new double[own.Length];
            double[] aliensOutputs = new double[aliens.Length];
            for (int i = 0; i < own.Length; i++)
                ownOutputs[i] = GetNeuronOutput(neuron, own[i], p, w);
            for (int i = 0; i < aliens.Length; i++)
                aliensOutputs[i] = GetNeuronOutput(neuron, aliens[i], p, w);
            Feature ownFeature = new Feature(ownOutputs);
            Feature aliensFeature = new Feature(aliensOutputs);
            if (minimalSquare < 1)
            {
                double square = Statistica.EvaluateSquare(ownFeature, aliensFeature, 100);
                if (square > minimalSquare)
                    return null;
            }
            double thresholdCoef = 1;
            double left_own = ownFeature.Mx - thresholdCoef_2 * thresholdCoef * ownFeature.Sx;
            double right_own = ownFeature.Mx + thresholdCoef_2 * thresholdCoef * ownFeature.Sx;
            double delta1 = aliensFeature.GetDistributionFunction(left_own);
            double delta = aliensFeature.GetDistributionFunction(right_own);
            double delta2 = delta - delta1;
            while (delta2 < 0.1)
            {
                thresholdCoef = thresholdCoef * 1.05;
                left_own = ownFeature.Mx - thresholdCoef_2 * thresholdCoef * ownFeature.Sx;
                right_own = ownFeature.Mx + thresholdCoef_2 * thresholdCoef * ownFeature.Sx;
                delta1 = aliensFeature.GetDistributionFunction(left_own);
                delta = aliensFeature.GetDistributionFunction(right_own);
                delta2 = delta - delta1;
            }
            double delta3 = 1 - delta;
            return GetThresholds_andSetTableIndex_inside(left_own, right_own, delta1, delta2, delta3, ownFeature, aliensFeature, key, rand);
        }

        public double[][] GetMetaFeaturesOfSecondOrder(MetaFeature[] neuron, double[][] normalizedFetures, double p)
        {
            double[][] res = new double[normalizedFetures.Length][];
            for (int j = 0; j < normalizedFetures.Length; j++)
            {
                double[] metaFeatures = new double[neuron.Length];
                double my = Math.Abs(Math.Pow(Math.Abs(normalizedFetures[j][neuron[0].j]), p) - Math.Pow(Math.Abs(normalizedFetures[j][neuron[0].t]), p));
                metaFeatures[0] = my;
                for (int i = 1; i < neuron.Length; i++)
                {
                    metaFeatures[i] = Math.Abs(Math.Pow(Math.Abs(normalizedFetures[j][neuron[i].j]), p) - Math.Pow(Math.Abs(normalizedFetures[j][neuron[i].t]), p));
                    my = Statistica.Mx_rct(my, metaFeatures[i], i + 1);
                }
                for (int i = 0; i < neuron.Length; i++)
                    metaFeatures[i] = Math.Pow(metaFeatures[i] - my, 2);
                res[j] = metaFeatures;
            }
            return res;
        }

        private double[] GetW(MetaFeature[] neuron, double[][] own, double[][] aliens, double p)
        {
            double[][] own_meta = GetMetaFeaturesOfSecondOrder(neuron, own, p);
            double[][] aliens_meta = GetMetaFeaturesOfSecondOrder(neuron, aliens, p);
            double[] res = new double[neuron.Length];
            for (int i = 0; i < neuron.Length; i++)
            {
                double m_own = own_meta[0][i];
                m_own = Statistica.Mx_rct(m_own, own_meta[1][i], 2);
                double d_own = (Math.Pow(own_meta[0][i] - m_own, 2) + Math.Pow(own_meta[1][i] - m_own, 2)) / 2;
                for (int j = 2; j < own_meta.Length; j++)
                {
                    m_own = Statistica.Mx_rct(m_own, own_meta[j][i], j + 1);
                    d_own = Statistica.Dx_rct(d_own, m_own, own_meta[j][i], j + 1);
                }
                double m_aliens = aliens_meta[0][i];
                m_aliens = Statistica.Mx_rct(m_aliens, aliens_meta[1][i], 2);
                double d_aliens = (Math.Pow(aliens_meta[0][i] - m_aliens, 2) + Math.Pow(aliens_meta[1][i] - m_aliens, 2)) / 2;
                for (int j = 2; j < aliens_meta.Length; j++)
                {
                    m_aliens = Statistica.Mx_rct(m_aliens, aliens_meta[j][i], j + 1);
                    d_aliens = Statistica.Dx_rct(d_aliens, m_aliens, aliens_meta[j][i], j + 1);
                }
                d_own = Math.Sqrt(d_own);
                d_aliens = Math.Sqrt(d_aliens);
                res[i] = Math.Abs(m_own - m_aliens) / (d_own * d_aliens);
            }
            return res;
        }

        public double GetNeuronOutput(MetaFeature[] neuron, double[] normalizedFetureVector, double p, double[] w)
        {
            double[] metaFeatures = new double[neuron.Length];
            double my = Math.Abs(Math.Pow(Math.Abs(normalizedFetureVector[neuron[0].j]), p) - Math.Pow(Math.Abs(normalizedFetureVector[neuron[0].t]), p));
            metaFeatures[0] = my;
            for (int i = 1; i < neuron.Length; i++)
            {
                metaFeatures[i] = Math.Abs(Math.Pow(Math.Abs(normalizedFetureVector[neuron[i].j]), p) - Math.Pow(Math.Abs(normalizedFetureVector[neuron[i].t]), p));
                my = Statistica.Mx_rct(my, metaFeatures[i], i + 1);
            }
            double my___ = Math.Pow(metaFeatures[0] - my, 2) * w[0];
            for (int i = 1; i < neuron.Length; i++)
            {
                metaFeatures[i] = Math.Pow(metaFeatures[i] - my, 2) * w[i];
                my___ = Statistica.Mx_rct(my___, metaFeatures[i], i + 1);
            }
            my___ = Math.Sqrt(my___);
            return my___;
        }

        public bool[] GetNeuronActivation(double y, double[] thresholds, int tableIndex)
        {
            if (y < thresholds[0])
                return _tables_patterns[tableIndex][0];
            if ((thresholds[0] <= y) && (y < thresholds[1]))
                return _tables_patterns[tableIndex][1];
            if ((thresholds[1] <= y) && (y < thresholds[2]))
                return _tables_patterns[tableIndex][2];
            return _tables_patterns[tableIndex][3];
        }
        public double[][] GetThresholds()
        {
            return _thresholds.ToArray();
        }

        public int[] AnalyzeFeatureImportance()
        {
            int featureCount = _sx_stranger?.Length ?? 0;
            int[] connectionsCount = new int[featureCount];

            foreach (var neuron in _synapses)
            {
                foreach (var synapse in neuron)
                {
                    connectionsCount[synapse.j]++;
                    connectionsCount[synapse.t]++;
                }
            }

            return connectionsCount;
        }

        public Dictionary<string, List<int>> GetFeatureGroupsByImportance(int[] connectionsCount)
        {
            var groups = new Dictionary<string, List<int>>()
            {
                ["CRITICAL"] = new List<int>(),     // 14+ связей
                ["HIGH"] = new List<int>(),         // 7-13 связей
                ["MEDIUM"] = new List<int>(),       // 3-6 связей
                ["LOW"] = new List<int>(),          // 1-2 связи
                ["IGNORE"] = new List<int>()        // 0 связей
            };

            for (int i = 0; i < connectionsCount.Length; i++)
            {
                int count = connectionsCount[i];

                if (count >= 14)
                    groups["CRITICAL"].Add(i);
                else if (count >= 7)
                    groups["HIGH"].Add(i);
                else if (count >= 3)
                    groups["MEDIUM"].Add(i);
                else if (count >= 1)
                    groups["LOW"].Add(i);
                else
                    groups["IGNORE"].Add(i);
            }

            return groups;
        }
        
        public double GetNeuronRawOutput(MetaFeature[] neuron, double[] normalizedFeatureVector, double p, double[] w)
        {
            return GetNeuronOutput(neuron, normalizedFeatureVector, p, w);
        }

        public double[] GetThresholdGradient(double[] features, BitArray targetKey, double epsilon = 1e-4)
        {
            int n = features.Length;
            double[] gradient = new double[n];

            double[] baseOutputs = new double[_synapses.Count];
            for (int i = 0; i < _synapses.Count; i++)
            {
                baseOutputs[i] = GetNeuronRawOutput(_synapses[i],
                    Statistica.GetVectorOfNormalizedFeaturesValues(features, _sx_stranger, 0.9),
                    0.9, _w[i]);
            }

            for (int j = 0; j < n; j++)
            {
                double[] featuresPlus = (double[])features.Clone();
                featuresPlus[j] += epsilon;

                double[] outputsPlus = new double[_synapses.Count];
                for (int i = 0; i < _synapses.Count; i++)
                {
                    outputsPlus[i] = GetNeuronRawOutput(_synapses[i],
                        Statistica.GetVectorOfNormalizedFeaturesValues(featuresPlus, _sx_stranger, 0.9),
                        0.9, _w[i]);
                }

             
                double[] featuresMinus = (double[])features.Clone();
                featuresMinus[j] -= epsilon;

                double[] outputsMinus = new double[_synapses.Count];
                for (int i = 0; i < _synapses.Count; i++)
                {
                    outputsMinus[i] = GetNeuronRawOutput(_synapses[i],
                        Statistica.GetVectorOfNormalizedFeaturesValues(featuresMinus, _sx_stranger, 0.9),
                        0.9, _w[i]);
                }

                
                double gradSum = 0;
                for (int i = 0; i < _synapses.Count; i++)
                {
                    
                    bool[] targetBits = new bool[2];
                    targetBits[0] = targetKey[i * 2];
                    targetBits[1] = targetKey[i * 2 + 1];

                   
                    int tableIndex = _tablesIndexes[i];
                    int targetInterval = -1;
                    for (int k = 0; k < 4; k++)
                    {
                        if (_tables_patterns[tableIndex][k][0] == targetBits[0] &&
                            _tables_patterns[tableIndex][k][1] == targetBits[1])
                        {
                            targetInterval = k;
                            break;
                        }
                    }

                    if (targetInterval != -1)
                    {
                        
                        double[] thresholds = _thresholds[i];
                        double targetValue;
                        if (targetInterval == 0)
                            targetValue = thresholds[0] - 1;
                        else if (targetInterval == 1)
                            targetValue = (thresholds[0] + thresholds[1]) / 2;
                        else if (targetInterval == 2)
                            targetValue = (thresholds[1] + thresholds[2]) / 2;
                        else
                            targetValue = thresholds[2] + 1;

                        
                        double lossPlus = Math.Abs(outputsPlus[i] - targetValue);
                        double lossMinus = Math.Abs(outputsMinus[i] - targetValue);
                        gradSum += (lossPlus - lossMinus) / (2 * epsilon);
                    }
                }

                gradient[j] = gradSum / _synapses.Count;
            }

            return gradient;
        }

        public int[] GetInfluentialFeatures(int minConnections = 1)
        {
            int[] connections = AnalyzeFeatureImportance();
            List<int> influential = new List<int>();

            for (int i = 0; i < connections.Length; i++)
            {
                if (connections[i] >= minConnections)
                {
                    influential.Add(i);
                }
            }

            Console.WriteLine($"Из {connections.Length} признаков влияющих: {influential.Count} " +
                             $"(игнорируем {connections.Length - influential.Count})");

            return influential.ToArray();
        }

        public void PrintFeatureStatistics()
        {
            int[] connections = AnalyzeFeatureImportance();

            var stats = new Dictionary<int, int>();
            foreach (int count in connections)
            {
                if (!stats.ContainsKey(count))
                    stats[count] = 0;
                stats[count]++;
            }

            Console.WriteLine("\n Статистика связей признаков:");
            Console.WriteLine("────────────────────────────────");
            foreach (var kv in stats.OrderBy(x => x.Key))
            {
                string desc = kv.Key switch
                {
                    0 => "НЕ ВЛИЯЮТ",
                    1 => "Слабо влияют",
                    2 => "Средне влияют",
                    _ when kv.Key >= 3 => "Сильно влияют",
                    _ => "Другие"
                };

                double percent = (double)kv.Value / connections.Length * 100;
                Console.WriteLine($"{kv.Key,2} связей: {kv.Value,4} признаков ({percent,5:F1}%) - {desc}");
            }
        }

        public int[] DetermineCorrectNeuronStates(BitArray targetKey)
        {
            int neuronCount = _synapses.Count;
            int[] correctStates = new int[neuronCount];

            for (int i = 0; i < neuronCount; i++)
            {
                bool bit1 = targetKey[i * 2];
                bool bit2 = targetKey[i * 2 + 1];

                int tableIndex = _tablesIndexes[i];
                for (int state = 0; state < 4; state++)
                {
                    bool[] stateBits = _tables_patterns[tableIndex][state];
                    if (stateBits[0] == bit1 && stateBits[1] == bit2)
                    {
                        correctStates[i] = state;
                        break;
                    }
                }
            }

            return correctStates;
        }

        public double[] GetTargetYValues(BitArray targetKey)
        {
            int neuronCount = _synapses.Count;
            double[] targetY = new double[neuronCount];
            int[] correctStates = DetermineCorrectNeuronStates(targetKey);

            for (int i = 0; i < neuronCount; i++)
            {
                double[] thresholds = _thresholds[i];
                int state = correctStates[i];

                switch (state)
                {
                    case 0: // y < T_left
                        targetY[i] = thresholds[0] - 0.5;
                        break;
                    case 1: // T_left ≤ y < T_middle
                        targetY[i] = (thresholds[0] + thresholds[1]) / 2.0;
                        break;
                    case 2: // T_middle ≤ y < T_right
                        targetY[i] = (thresholds[1] + thresholds[2]) / 2.0;
                        break;
                    case 3: // y ≥ T_right
                        targetY[i] = thresholds[2] + 0.5;
                        break;
                }
            }

            return targetY;
        }

        
        private int[] DetermineCurrentStates(double[] features)
        {
            int neuronCount = _synapses.Count;
            int[] states = new int[neuronCount];

            double[] normalizedFeatures = Statistica.GetVectorOfNormalizedFeaturesValues(features, _sx_stranger, 0.9);

            for (int i = 0; i < neuronCount; i++)
            {
                double y = GetNeuronRawOutput(_synapses[i], normalizedFeatures, 0.9, _w[i]);
                states[i] = GetNeuronState(y, _thresholds[i]);
            }

            return states;
        }

        private int GetNeuronState(double y, double[] thresholds)
        {
            if (y < thresholds[0]) return 0;
            if (y < thresholds[1]) return 1;
            if (y < thresholds[2]) return 2;
            return 3;
        }

        public int CalculateHammingDistance(BitArray a, BitArray b)
        {
            int distance = 0;
            for (int i = 0; i < a.Length; i++)
            {
                if (a[i] != b[i]) distance++;
            }
            return distance;
        }


        public double[] GetNeuronOutputs(double[] features)
        {
            int neuronCount = _synapses.Count;
            double[] outputs = new double[neuronCount];

            // Нормализуем признаки
            double[] normalized = Statistica.GetVectorOfNormalizedFeaturesValues(features, _sx_stranger, 0.9);

            // Вычисляем выходы всех нейронов
            for (int i = 0; i < neuronCount; i++)
            {
                outputs[i] = GetNeuronRawOutput(_synapses[i], normalized, 0.9, _w[i]);
            }

            return outputs;
        }

        public double[] EfficientAttack(double[] initialFeatures, BitArray targetKey,
                                        int iterations = 800, double learningRate = 0.01,
                                        double averageOwnTrain = 10.0)
        {
            BitArray initialCode = VerifyImage(initialFeatures);
            int initialHem = CalculateHammingDistance(initialCode, targetKey);
            Console.WriteLine($"Начальный Хэмминг перед атакой = {initialHem}");

            if (initialHem <= 5)
                return (double[])initialFeatures.Clone();

            double[] current = (double[])initialFeatures.Clone();
            Random rand = new Random();

            double baseLR = learningRate;

            int[] influentialFeatures = GetInfluentialFeatures(minConnections: 1);
            double[] targetY = GetTargetYValues(targetKey);

            Console.WriteLine($"\n Атака на {iterations} итераций, LR={baseLR}");
            Console.WriteLine($"Влияющих признаков: {influentialFeatures.Length}");

            int bestHem = initialHem;
            double[] bestFeatures = (double[])current.Clone();
            int noImprovementCount = 0;
            int plateauCount = 0;

            for (int iter = 0; iter < iterations; iter++)
            {
                double currentLR = Math.Max(learningRate * Math.Exp(-iter / 200.0), 0.005);

                int[] currentStates = DetermineCurrentStates(current);
                int[] correctStates = DetermineCorrectNeuronStates(targetKey);
                double[] currentY = GetNeuronOutputs(current);

                List<int> wrongNeurons = new List<int>();
                for (int i = 0; i < currentStates.Length; i++)
                {
                    if (currentStates[i] != correctStates[i])
                        wrongNeurons.Add(i);
                }

                // Стратегия: если мало неправильных нейронов, фокусируемся только на них
                bool focusMode = (wrongNeurons.Count < 30) && (iter > 50);

                double[] gradient = new double[current.Length];

                foreach (int idx in influentialFeatures)
                {
                    double epsilon = 1e-6;

                    double[] plusFeatures = (double[])current.Clone();
                    plusFeatures[idx] += epsilon;
                    double[] yPlus = GetNeuronOutputs(plusFeatures);

                    double[] minusFeatures = (double[])current.Clone();
                    minusFeatures[idx] -= epsilon;
                    double[] yMinus = GetNeuronOutputs(minusFeatures);

                    double lossPlus = 0;
                    double lossMinus = 0;

                    for (int i = 0; i < yPlus.Length; i++)
                    {
                        double weight = 1.0;

                        if (focusMode)
                        {
                            // В режиме фокуса
                            if (wrongNeurons.Contains(i))
                            {
                                weight = 2.0;

                                // Если очень далеко от цели - больший вес
                                double distance = Math.Abs(currentY[i] - targetY[i]);
                                if (distance > 5.0) weight = 3.0;
                                else if (distance > 2.0) weight = 2.5;
                            }
                            else
                            {
                                // Правильный нейрон: небольшой защитный вес
                                weight = 0.3;
                            }
                        }
                        else
                        {
                            // Стандартный режим
                            if (currentStates[i] == correctStates[i])
                            {
                                // Правильный нейрон: защищаем
                                double y = currentY[i];
                                double[] thresholds = _thresholds[i];
                                int state = correctStates[i];

                                double margin = 0;
                                if (state == 0) margin = thresholds[0] - y;
                                else if (state == 1) margin = Math.Min(y - thresholds[0], thresholds[1] - y);
                                else if (state == 2) margin = Math.Min(y - thresholds[1], thresholds[2] - y);
                                else margin = y - thresholds[2];

                                // Защита пропорциональна близости к границе
                                if (margin < 0.2) weight = 1.5;
                                else if (margin < 0.5) weight = 0.8;
                                else if (margin < 1.0) weight = 0.4;
                                else weight = 0.2;
                            }
                            else
                            {
                                // Неправильный нейрон
                                weight = 1.5;
                            }
                        }

                        double diffPlus = yPlus[i] - targetY[i];
                        double diffMinus = yMinus[i] - targetY[i];
                        lossPlus += weight * diffPlus * diffPlus;
                        lossMinus += weight * diffMinus * diffMinus;
                    }

                    gradient[idx] = (lossPlus - lossMinus) / (2 * epsilon);

                    // Мягкое ограничение градиента
                    double maxGrad = 5.0;
                    if (Math.Abs(gradient[idx]) > maxGrad)
                        gradient[idx] = Math.Sign(gradient[idx]) * maxGrad;
                }

                double momentum = 0.3;
                double[] velocity = new double[current.Length];

                foreach (int idx in influentialFeatures)
                {
                    velocity[idx] = momentum * velocity[idx] + currentLR * gradient[idx];
                    current[idx] -= velocity[idx];

                    current[idx] = Math.Max(-2.0, Math.Min(2.0, current[idx]));
                }


                if (iter % 10 == 0 || iter < 50)
                {
                    BitArray code = VerifyImage(current);
                    int hem = CalculateHammingDistance(code, targetKey);

                    int correct = 0;
                    for (int i = 0; i < currentStates.Length; i++)
                        if (currentStates[i] == correctStates[i]) correct++;


                    if (hem < bestHem)
                    {
                        bestHem = hem;
                        bestFeatures = (double[])current.Clone();
                        noImprovementCount = 0;
                        plateauCount = 0;

                        Console.WriteLine($" Iter {iter,4}: Hamming={hem,3} (новый лучший!), " +
                                        $"Неправ={128 - correct,2}, LR={currentLR:F4}");
                    }
                    else
                    {
                        noImprovementCount++;
                        plateauCount++;

                        if (iter % 50 == 0)
                        {
                            Console.WriteLine($"Iter {iter,4}: Hamming={hem,3} (лучший: {bestHem,3}), " +
                                            $"Неправ={128 - correct,2}, LR={currentLR:F4}");
                        }
                    }

                    if (hem <= averageOwnTrain)
                    {
                        Console.WriteLine($"\n Хэмминг = {hem}");
                        return current;
                    }

                    // Адаптивная стратегия при плато
                    if (plateauCount > 100 && hem > 20)
                    {
                        Console.WriteLine($"\n Обнаружено плато. Меняем стратегию...");

                        // Возвращаемся к лучшему результату
                        current = (double[])bestFeatures.Clone();

                        // Применяем целевую атаку на оставшиеся нейроны
                        current = TargetedCorrection(current, targetKey, wrongNeurons);

                        plateauCount = 0;
                        noImprovementCount = 0;

                        code = VerifyImage(current);
                        hem = CalculateHammingDistance(code, targetKey);
                        Console.WriteLine($"После коррекции: Hamming={hem}");
                    }

                    if (noImprovementCount > 150 && hem > 30)
                    {
                        Console.WriteLine($"   Добавляем МАЛЕНЬКИЙ шум");

                        // Очень маленький шум только к топ-1 признаку
                        int[] connections = AnalyzeFeatureImportance();
                        int topFeature = Enumerable.Range(0, connections.Length)
                            .Where(i => connections[i] > 0)
                            .OrderByDescending(i => connections[i])
                            .First();

                        double noise = (rand.NextDouble() - 0.5) * 0.1;
                        current[topFeature] += noise;
                        current[topFeature] = Math.Max(-2.0, Math.Min(2.0, current[topFeature]));

                        noImprovementCount = 100;
                    }
                }
            }

            Console.WriteLine($"\n Атака завершена. Лучший Хэмминг: {bestHem}");
            return bestFeatures;
        }


        // Атака с использованием дискриминатора
        public double[] DiscriminatorGuidedAttack(double[] initialFeatures, BitArray targetKey,
                                                  InferenceSession discriminatorSession,
                                                  int[] influentialFeatures,
                                                  int iterations = 500,
                                                  double learningRate = 0.01,
                                                  double averageOwnTrain = 10.0,
                                                  double discriminatorWeight = 0.5)
        {
            Console.WriteLine("\n=== АТАКА С ДИСКРИМИНАТОРОМ ===");
            Console.WriteLine($"Целевой класс: {targetKey}");
            Console.WriteLine($"Параметры: итераций={iterations}, LR={learningRate}, вес дискриминатора={discriminatorWeight}");

            double[] current = (double[])initialFeatures.Clone();
            Random rand = new Random();

            double[] targetY = GetTargetYValues(targetKey);
            int bestHem = CalculateHammingDistance(VerifyImage(current), targetKey);
            double[] bestFeatures = (double[])current.Clone();

            double[] velocity = new double[current.Length];
            double momentum = 0.9;
            int noImprovementCount = 0;

            Console.WriteLine($"Влияющих признаков: {influentialFeatures.Length}");

            for (int iter = 0; iter < iterations; iter++)
            {
                double currentLR = Math.Max(learningRate * (1.0 - iter / (double)iterations), 0.005);


                double[] hemGradient = ComputeHammingGradient(current, targetKey, targetY, influentialFeatures);

                double[] discGradient = ComputeDiscriminatorGradient(current, discriminatorSession, influentialFeatures);

                double[] gradient = new double[current.Length];
                for (int i = 0; i < current.Length; i++)
                {
                    gradient[i] = hemGradient[i] - discriminatorWeight * discGradient[i];

                    gradient[i] += 0.001 * current[i];
                }

                for (int idx = 0; idx < current.Length; idx++)
                {
                    velocity[idx] = momentum * velocity[idx] + currentLR * gradient[idx];
                    current[idx] -= velocity[idx];
                    current[idx] = Math.Max(-3.0, Math.Min(3.0, current[idx]));
                }

                if (iter % 20 == 0)
                {
                    BitArray code = VerifyImage(current);
                    int hem = CalculateHammingDistance(code, targetKey);
                    float discScore = GetDiscriminatorScore(current, discriminatorSession);

                    if (hem < bestHem)
                    {
                        bestHem = hem;
                        bestFeatures = (double[])current.Clone();
                        noImprovementCount = 0;
                        Console.WriteLine($"Iter {iter,4}: Hem={hem,3}, DiscScore={discScore:F4}, LR={currentLR:F4} [новый лучший результат]");
                    }
                    else
                    {
                        noImprovementCount++;
                        if (iter % 100 == 0)
                        {
                            Console.WriteLine($"Iter {iter,4}: Hem={hem,3}, DiscScore={discScore:F4}, LR={currentLR:F4}");
                        }
                    }

                    if (bestHem <= averageOwnTrain)
                        break;

                    // При застревании добавляем шум
                    if (noImprovementCount > 100 && bestHem > 20)
                    {
                        Console.WriteLine($" Добавляем шум для выхода из плато");
                        foreach (int idx in influentialFeatures.Take(10))
                        {
                            current[idx] += (rand.NextDouble() - 0.5) * 0.1;
                            current[idx] = Math.Max(-3.0, Math.Min(3.0, current[idx]));
                        }
                        noImprovementCount = 50;
                    }
                }
            }

            Console.WriteLine($"\n=== РЕЗУЛЬТАТ АТАКИ С ДИСКРИМИНАТОРОМ ===");
            Console.WriteLine($"Лучший Хэмминг: {bestHem}");

            return bestFeatures;
        }

        // Вспомогательный метод для градиента по Хэммингу
        private double[] ComputeHammingGradient(double[] features, BitArray targetKey,
                                                double[] targetY, int[] influentialFeatures)
        {
            double[] gradient = new double[features.Length];
            double epsilon = 1e-6;

            foreach (int idx in influentialFeatures)
            {
                double[] featuresPlus = (double[])features.Clone();
                double[] featuresMinus = (double[])features.Clone();
                featuresPlus[idx] += epsilon;
                featuresMinus[idx] -= epsilon;

                double[] yPlus = GetNeuronOutputs(featuresPlus);
                double[] yMinus = GetNeuronOutputs(featuresMinus);

                double lossPlus = 0, lossMinus = 0;
                for (int i = 0; i < yPlus.Length; i++)
                {
                    double diffPlus = yPlus[i] - targetY[i];
                    double diffMinus = yMinus[i] - targetY[i];
                    lossPlus += diffPlus * diffPlus;
                    lossMinus += diffMinus * diffMinus;
                }

                gradient[idx] = (lossPlus - lossMinus) / (2 * epsilon);

                // Ограничение градиента
                if (Math.Abs(gradient[idx]) > 10.0)
                    gradient[idx] = Math.Sign(gradient[idx]) * 10.0;
            }

            return gradient;
        }

        // Получение score дискриминатора
        private float GetDiscriminatorScore(double[] features, InferenceSession discriminatorSession)
        {
            float[] floatFeatures = features.Select(f => (float)f).ToArray();
            var inputTensor = new DenseTensor<float>(floatFeatures, new int[] { 1, Program.numImagesPerClass });
            var inputName = discriminatorSession.InputMetadata.First().Key;
            var results = discriminatorSession.Run(new[] {
        NamedOnnxValue.CreateFromTensor(inputName, inputTensor)
    });
            return results.First().AsTensor<float>()[0];
        }

        // Градиент дискриминатора
        private double[] ComputeDiscriminatorGradient(double[] features, InferenceSession discriminatorSession,
                                                      int[] influentialFeatures)
        {
            double[] gradient = new double[features.Length];
            double epsilon = 1e-4;

            foreach (int idx in influentialFeatures)
            {
                double[] featuresPlus = (double[])features.Clone();
                double[] featuresMinus = (double[])features.Clone();
                featuresPlus[idx] += epsilon;
                featuresMinus[idx] -= epsilon;

                float scorePlus = GetDiscriminatorScore(featuresPlus, discriminatorSession);
                float scoreMinus = GetDiscriminatorScore(featuresMinus, discriminatorSession);

                gradient[idx] = (scorePlus - scoreMinus) / (2 * epsilon);

                if (Math.Abs(gradient[idx]) > 5.0)
                    gradient[idx] = Math.Sign(gradient[idx]) * 5.0;
            }

            return gradient;
        }


        //  целевая коррекция конкретных нейронов
        private double[] TargetedCorrection(double[] features, BitArray targetKey, List<int> wrongNeurons)
        {
            if (wrongNeurons.Count == 0) return features;

            Console.WriteLine($"\n Целевая коррекция {wrongNeurons.Count} нейронов");

            double[] current = (double[])features.Clone();
            double[] targetY = GetTargetYValues(targetKey);

            foreach (int neuronIdx in wrongNeurons)
            {
                var neuron = _synapses[neuronIdx];
                double currentY = GetNeuronOutputs(current)[neuronIdx];
                double desiredY = targetY[neuronIdx];

                double deltaY = desiredY - currentY;

                if (Math.Abs(deltaY) < 0.1) continue;

                List<int> neuronFeatures = new List<int>();
                foreach (var synapse in neuron)
                {
                    neuronFeatures.Add(synapse.j);
                    neuronFeatures.Add(synapse.t);
                }

                neuronFeatures = neuronFeatures.Distinct().ToList();
                double direction = Math.Sign(deltaY);

                double[] testMagnitudes = { 0.1, 0.2, 0.3, 0.5 };

                foreach (double magnitude in testMagnitudes)
                {
                    double[] test = (double[])current.Clone();


                    foreach (int featureIdx in neuronFeatures)
                    {
                        test[featureIdx] += direction * magnitude;
                        test[featureIdx] = Math.Max(-3.0, Math.Min(3.0, test[featureIdx]));
                    }

                    double newY = GetNeuronOutputs(test)[neuronIdx];

                    if (Math.Abs(newY - desiredY) < Math.Abs(currentY - desiredY))
                    {
                        current = test;
                        currentY = newY;

                        Console.WriteLine($"  Нейрон {neuronIdx}: {currentY:F2} → {newY:F2} (Δ={magnitude:F2})");


                        if (Math.Abs(newY - desiredY) < 1.0)
                            break;
                    }
                }

                // Если все еще далеко от цели - пробуем противоположное направление
                if (Math.Abs(currentY - desiredY) > 5.0)
                {
                    Console.WriteLine($"  ⚠️ Нейрон {neuronIdx} далеко от цели. Пробуем обратное направление...");

                    double[] test = (double[])current.Clone();
                    foreach (int featureIdx in neuronFeatures)
                    {
                        test[featureIdx] -= direction * 0.5;
                        test[featureIdx] = Math.Max(-3.0, Math.Min(3.0, test[featureIdx]));
                    }

                    double newY = GetNeuronOutputs(test)[neuronIdx];
                    if (Math.Abs(newY - desiredY) < Math.Abs(currentY - desiredY))
                    {
                        current = test;
                        Console.WriteLine($"  Нейрон {neuronIdx}: обратное направление помогло! {currentY:F2} → {newY:F2}");
                    }
                }
            }

            return current;
        }

        public int[] GetNeuronStatesFromFeatures(double[] features)
        {
            int[] states = new int[_synapses.Count];
            double[] normalized = Statistica.GetVectorOfNormalizedFeaturesValues(features, _sx_stranger, 0.9);

            for (int i = 0; i < _synapses.Count; i++)
            {
                double y = GetNeuronRawOutput(_synapses[i], normalized, 0.9, _w[i]);
                states[i] = GetNeuronState(y, _thresholds[i]);
            }
            return states;
        }

        // консенсус-паттерн из нескольких изображений
        public int[] GetConsensusPattern(List<double[]> samples)
        {
            if (samples.Count == 0) return null;

            int neuronCount = _synapses.Count;
            int[] consensus = new int[neuronCount];

            for (int neuron = 0; neuron < neuronCount; neuron++)
            {
                Dictionary<int, int> stateCounts = new Dictionary<int, int>();

                foreach (var sample in samples)
                {
                    double[] normalized = Statistica.GetVectorOfNormalizedFeaturesValues(sample, _sx_stranger, 0.9);
                    double y = GetNeuronRawOutput(_synapses[neuron], normalized, 0.9, _w[neuron]);
                    int state = GetNeuronState(y, _thresholds[neuron]);

                    if (!stateCounts.ContainsKey(state))
                        stateCounts[state] = 0;
                    stateCounts[state]++;
                }

                consensus[neuron] = stateCounts.OrderByDescending(x => x.Value).First().Key;
            }

            return consensus;
        }

        

    }


    public class Feature
    {
        private double _mx;
        private double _dx;
        private double _sx;

        private static double Erf(double x)
        {
            double a1 = 0.254829592;
            double a2 = -0.284496736;
            double a3 = 1.421413741;
            double a4 = -1.453152027;
            double a5 = 1.061405429;
            double p = 0.3275911;
            int sign = 1;
            if (x < 0)
                sign = -1;
            x = Math.Abs(x);
            double t = 1.0 / (1.0 + p * x);
            double y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * Math.Exp(-x * x);
            return sign * y;
        }

        public Feature(double[] featureValues)
        {
            _mx = Statistica.Mx(featureValues);
            _dx = Statistica.Dx(featureValues, _mx);
            _sx = Math.Sqrt(_dx);
        }

        public double Mx
        { get { return _mx; } }

        public double Dx
        { get { return _dx; } }

        public double Sx
        { get { return _sx; } }

        public double GetDensityOfProb(double x)
        { return Math.Exp(-(((x - _mx) * (x - _mx)) / (2 * _dx))) / (Math.Sqrt(_dx) * Math.Sqrt(2 * Math.PI)); }

        public double GetDistributionFunction(double x)
        { return (1 + Erf((x - _mx) / Math.Sqrt(2 * _dx))) / 2; }

        public double GetMinimumLimit()
        { return _mx - (4 * _sx); }

        public double GetMaximumLimit()
        { return _mx + (4 * _sx); }
    }


    public struct MetaFeature
    {
        public int j; // номер первого признака в паре
        public int t; // номер второго признака в паре
    }

    public static class KeyFactory
    {
        public static BitArray GetKey(Random random, int neuronsNumber, int bitsPerNeuron = 2)
        {
            BitArray key = new BitArray(neuronsNumber * bitsPerNeuron);
            for (int i = 0; i < neuronsNumber * bitsPerNeuron; i++)
                if (random.Next(0, bitsPerNeuron) == 0)
                    key[i] = true;
                else
                    key[i] = false;
            return key;
        }
    }

    public static class DataFactory
    {
        // Сгенерировать данные (Чем больше разница между mx_min и mx_max и меньше классов, тем информативнее признаки)
        public static List<List<double[]>> GetImgClassesWithCorralatedFeatures(Random r, int featureCount, int imageClassesCount, int imgPerClass, double mx_min, double mx_max)
        {
            List<List<double[]>> data = new List<List<double[]>>();
            List<List<double[]>> res = new List<List<double[]>>();
            double dif = mx_max - mx_min;
            for (int i = 0; i < imageClassesCount; i++)
            {
                data.Add(new List<double[]>());
                res.Add(new List<double[]>());
                bool dirrectInverse = false;
                for (int j = 0; j < featureCount; j++)
                {
                    data[i].Add(new double[imgPerClass]);
                    double mx = r.NextDouble() * dif + mx_min;
                    for (int k = 0; k < data[i][j].Length; k++)
                        data[i][j][k] = GenerateFeatureValue(mx, 1, r);
                    Array.Sort(data[i][j]);
                    if (dirrectInverse)
                        Array.Reverse(data[i][j]);
                    dirrectInverse = !dirrectInverse;
                }
                for (int k = 0; k < imgPerClass; k++)
                {
                    res[i].Add(new double[featureCount]);
                    for (int j = 0; j < featureCount; j++)
                        res[i][k][j] = data[i][j][k];
                }
            }
            data = null;
            return res;
        }

        public static double GenerateFeatureValue(double mx, double sx, Random r)
        {
            double summa = 0;
            for (int i = 0; i < 12; i++)
                summa += r.NextDouble();
            summa = summa - 6;
            return (summa * sx) + mx;
        }
    }


    public static class Statistica
    {
        public static double Mx(List<double> x)
        {
            double result = 0;
            for (int i = 0; i < x.Count; i++)
                result = result + x[i];
            return result / x.Count;
        }
        public static double Mx(double[] x)
        {
            double result = 0;
            for (int i = 0; i < x.Length; i++)
                result = result + x[i];
            return result / x.Length;
        }


        public static double Sx(double[] x, double mx)
        { return Math.Sqrt(Dx(x, mx)); }
        public static double Sx(List<double> x)
        { return Math.Sqrt(Dx(x)); }


        public static double Dx(List<double> x)
        {
            double[] result = new double[x.Count];
            double m = Mx(x);
            for (int i = 0; i < x.Count; i++)
                result[i] = (x[i] - m) * (x[i] - m);
            return Mx(result);
        }
        public static double Dx(List<double> x, double mx)
        {
            double[] result = new double[x.Count];
            for (int i = 0; i < x.Count; i++)
                result[i] = (x[i] - mx) * (x[i] - mx);
            return Mx(result);
        }
        public static double Dx(double[] x)
        {
            double[] result = new double[x.Length];
            double m = Mx(x);
            for (int i = 0; i < x.Length; i++)
                result[i] = (x[i] - m) * (x[i] - m);
            return Mx(result);
        }
        public static double Dx(double[] x, double mx)
        {
            double[] result = new double[x.Length];
            for (int i = 0; i < x.Length; i++)
                result[i] = (x[i] - mx) * (x[i] - mx);
            return Mx(result);
        }


        public static double Mx_rct(double mx_prev, double x, int n)
        { return (((double)(n - 1) / n) * mx_prev) + (((double)1 / n) * x); }


        public static double Dx_rct(double disx_prev, double mx, double x, int n)
        { return (((double)(n - 2) / (n - 1)) * disx_prev) + (((double)1 / (n - 1)) * ((x - mx) * (x - mx))); }


        static public double EvaluateSquare(Feature own, Feature stranger, uint accuracy)
        {
            double min = own.GetMinimumLimit();
            double max = own.GetMaximumLimit();
            double min2 = stranger.GetMinimumLimit();
            double max2 = stranger.GetMaximumLimit();
            if (min > min2) min = min2;
            if (max < max2) max = max2;
            double e = 0;
            double step = (max - min) / accuracy;
            if (step == 0)
                return 1;
            double st = min;
            int counter = 0;
            while ((st < max) && (counter < 10000))
            {
                double t_i = own.GetDensityOfProb(st);
                double t_j = stranger.GetDensityOfProb(st);
                double T1 = t_j > t_i ? t_i : t_j;
                if ((!Double.IsNaN(T1)) && (!Double.IsInfinity(T1)))
                    e += T1 * step;
                st += step;
                counter++;
            }
            if (e == 0) e = e + ((double)1 / (100 * accuracy));
            return e;
        }

        public static double MomentCor(double[] x, double[] y)
        {
            double[] Mul = new double[x.Length];
            for (int i = 0; i < x.Length; i++)
                Mul[i] = x[i] * y[i];
            return Mx(Mul) - (Mx(x) * Mx(y));
        }

        public static double CoefCor(double[] x, double[] y)
        { return MomentCor(x, y) / (Math.Sqrt(Dx(x)) * Math.Sqrt(Dx(y))); }


        static public double[][] CalcCorrelationMatrix(double[][] featuresValues)
        {
            double[][] res = new double[featuresValues.Length][];
            for (ushort i = 0; i < featuresValues.Length; i++)
                res[i] = new double[featuresValues.Length];
            for (ushort i = 0; i < featuresValues.Length; i++)
            {
                res[i][i] = 1;
                for (ushort j = (ushort)(i + 1); j < featuresValues.Length; j++)
                {
                    res[i][j] = Statistica.CoefCor(featuresValues[j], featuresValues[i]);
                    res[j][i] = res[i][j];
                }
            }
            return res;
        }

        static public double[][] GetCrossSections(double[][] realizations)
        {
            double[][] res = new double[realizations[0].Length][];
            for (int j = 0; j < realizations[0].Length; j++)
            {
                res[j] = new double[realizations.Length];
                for (int i = 0; i < realizations.Length; i++)
                    res[j][i] = realizations[i][j];
            }
            return res;
        }

        static public double[] GetVectorOfNormalizedFeaturesValues(double[] allFeaturesValues, double[] sx, double p)
        {
            double[] res = new double[allFeaturesValues.Length];
            for (int j = 0; j < allFeaturesValues.Length; j++)
                res[j] = Math.Pow(Math.Abs(allFeaturesValues[j]) / sx[j], p);
            return res;
        }


    }

}