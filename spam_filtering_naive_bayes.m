% baca dataset
filename = 'spam.csv';
data = readtable(filename, 'TextType', 'string', 'ReadVariableNames', true);

labels = data.v1;
texts = data.v2;

% preprocessing sederhana
cleaned_texts = lower(texts);
cleaned_texts = regexprep(cleaned_texts, '[^a-zA-Z ]', ''); 
cleaned_texts = regexprep(cleaned_texts, '\s+', ' ');

% vocab
% unigram
words = split(join(cleaned_texts));
uniqueWords = unique(words);
stopWords = ["a", "an", "the", "and", "is", "to", "in", "of", "on", "for", ...
             "with", "you", "your", "it", "this", "that", "he", "she", ...
             "we", "they", "them", "his", "her", "its", "our"];
vocab = uniqueWords(~ismember(uniqueWords, stopWords));

% bigram
bigramVocab = [];
for i = 1:length(cleaned_texts)
    words = split(cleaned_texts(i));
    if length(words) > 1
        bigrams = strcat(words(1:end-1), "_", words(2:end));
        bigramVocab = [bigramVocab; bigrams];
    end
end
bigramVocab = unique(bigramVocab);

finalVocab = [vocab; bigramVocab];
numTexts = length(cleaned_texts);
numWords = length(finalVocab);

% matriks fitur
X = zeros(numTexts, numWords);
for i = 1:numTexts
    words = split(cleaned_texts(i));
    bigrams = [];
    if length(words) > 1
        bigrams = strcat(words(1:end-1), "_", words(2:end));
    end
    allTokens = [string(words); string(bigrams)];
    for j = 1:numWords
        X(i, j) = sum(allTokens == finalVocab(j));
    end
end

% normalisasi dg TF-IDF
docFrequency = sum(X > 0, 1);
idf = log(numTexts ./ (1 + docFrequency));
X = X .* idf;

% konversi label
y = double(labels == "spam");

% k-fold cross-validation
k = 5;
cvIndices = crossvalind('Kfold', y, k);
accuracies = zeros(k, 1);
precisions = zeros(k, 1);
recalls = zeros(k, 1);
f1_scores = zeros(k, 1);

for fold = 1:k
    trainIdx = (cvIndices ~= fold);
    testIdx = (cvIndices == fold);
    
    X_train = X(trainIdx, :);
    y_train = y(trainIdx);
    X_test = X(testIdx, :);
    y_test = y(testIdx);
    
    alpha = 1;
    pSpam = mean(y_train == 1);
    pHam = mean(y_train == 0);

    spamWordCounts = sum(X_train(y_train == 1, :), 1) + alpha;
    hamWordCounts = sum(X_train(y_train == 0, :), 1) + alpha;
    totalSpamWords = sum(spamWordCounts);
    totalHamWords = sum(hamWordCounts);

    pWordGivenSpam = spamWordCounts / totalSpamWords;
    pWordGivenHam = hamWordCounts / totalHamWords;

    y_pred = zeros(size(y_test));
    for i = 1:size(X_test, 1)
        logLikelihoodSpam = log(pSpam) + sum(X_test(i, :) .* log(pWordGivenSpam));
        logLikelihoodHam = log(pHam) + sum(X_test(i, :) .* log(pWordGivenHam));
        y_pred(i) = logLikelihoodSpam > logLikelihoodHam;
    end
    
    %evaluasi
    TP = sum((y_pred == 1) & (y_test == 1));
    FP = sum((y_pred == 1) & (y_test == 0));
    FN = sum((y_pred == 0) & (y_test == 1));
    TN = sum((y_pred == 0) & (y_test == 0));
    
    accuracies(fold) = mean(y_pred == y_test);
    precisions(fold) = TP / (TP + FP);
    recalls(fold) = TP / (TP + FN);
    f1_scores(fold) = 2 * (precisions(fold) * recalls(fold)) / (precisions(fold) + recalls(fold));
end

disp(['Cross-Validation Accuracy: ', num2str(mean(accuracies) * 100), '%']);
disp(['Precision: ', num2str(mean(precisions))]);
disp(['Recall: ', num2str(mean(recalls))]);
disp(['F1-Score: ', num2str(mean(f1_scores))]);

confMat = confusionmat(y_test, y_pred);
figure;
confusionchart(confMat, {'Ham', 'Spam'});
title('Confusion Matrix');
