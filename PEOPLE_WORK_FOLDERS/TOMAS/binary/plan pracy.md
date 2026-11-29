Przeczytałem notatki. Ich zawartość dobrze pasuje do Twojego zadania, bo prawie wszystko, co w nich jest o danych niezbalansowanych (sekcje 5, 7 i 10 w notatce o ewaluacji), stosuje się tu bezpośrednio.

### Do czego dążysz

Na końcu masz mieć **uzasadniony wybór najlepszego detektora** („wada czy brak wady”) i **ocenę systemu dwuetapowego**. Prowadzący najbardziej ocenia tok rozumowania, więc wynik musi być udokumentowany jako ciąg decyzji, każda z uzasadnieniem:

1. Dlaczego accuracy jest tu bezużyteczna i jaka metryka ją zastępuje.
2. Które algorytmy i ustawienia porównałeś i który wygrał.
3. Jak poradziłeś sobie z nierównowagą 85/15.
4. Jaki próg decyzyjny wybrałeś i dlaczego.
5. Których wad detektor nie zauważa i dlaczego.
6. Jak działa cały system dwuetapowy i gdzie powstają jego błędy.

### Kroki

**Krok 1. Definicja problemu i metryk**

- Klasa pozytywna (1) to wafel z wzorem wady (`isPattern = True`, ok. 15%), negatywna (0) to `none`.
- **Najpierw model „zawsze 0”** (`DummyClassifier`). Da ok. 85% accuracy przy recall = 0. To dokładnie przykład z sekcji 5 Twoich notatek: jedna tabela i od razu masz uzasadnienie, dlaczego nie używasz accuracy.
- **Metryka główna: F2.** Zgodnie z notatkami waży recall bardziej niż precision, a jeden przeoczony wadliwy wafel (FN) kosztuje w niej 4 razy więcej niż fałszywy alarm (FP). To dokładnie założenie Twojego zadania.
- **Metryki uzupełniające:** recall, precision, PR AUC (lepsza od ROC przy rzadkiej klasie, sekcja 7), MCC i G-mean, które uwzględniają obie klasy. ROC AUC podajesz z zastrzeżeniem, że przy niezbalansowaniu bywa zbyt optymistyczna.

**Krok 2. Dane**

- `LSWMD_labeled.pkl` (169 681 wafli), cechy `FEATURES_61`, etykieta `isPattern`.
- Foldy 1–4 służą do walidacji krzyżowej, fold 0 tylko do końcowego testu.
- Skalowanie w `Pipeline` (do tego zrobimy wspólny moduł z notatki „TODO”).

**Krok 3. Porównanie algorytmów**

| Algorytm                                             | Co strojesz                                               | Uwagi                                                                                                                                                                                             |
| ---------------------------------------------------- | --------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Naive Bayes (Gaussian)                               | `var_smoothing`                                           | szybki punkt odniesienia; cechy Radona są silnie skorelowane, więc założenie niezależności jest mocno złamane, a prawdopodobieństwa będą „zbyt pewne siebie” (dokładnie to opisują Twoje notatki) |
| Decision Tree                                        | `max_depth`, `min_samples_leaf`, `ccp_alpha`, `criterion` | interpretowalny: można pokazać pierwsze podziały drzewa                                                                                                                                           |
| Random Forest                                        | `n_estimators`, `max_features`, `max_depth`               | prawdopodobnie najlepszy; daje ważność cech                                                                                                                                                       |
| Logistic Regression                                  | `C`                                                       | liniowy punkt odniesienia, dobrze skalibrowane prawdopodobieństwa                                                                                                                                 |
| SVM                                                  | `C`, `gamma` (RBF)                                        | patrz uwaga niżej                                                                                                                                                                                 |
| KNN                                                  | `k`, `weights`                                            | opcjonalnie                                                                                                                                                                                       |
| Gradient Boosting (`HistGradientBoostingClassifier`) | `learning_rate`, `max_depth`                              | spoza zajęć, ale zwykle najmocniejszy na danych tabelarycznych; plus za „algorytmy spoza kursu”                                                                                                   |

**Uwaga praktyczna o SVM.** SVM z jądrem RBF na ok. 136 tysiącach przykładów treningowych będzie liczył się godzinami albo zabraknie pamięci, bo jego koszt rośnie mniej więcej kwadratowo z liczbą przykładów. Rozwiązania: liniowy SVM (`LinearSVC`) na całości, a RBF na losowej podpróbce (np. 20 tysięcy) albo z aproksymacją jądra (`Nystroem`). To też jest dobra obserwacja do artykułu (kryterium „scalability” z sekcji 8 notatek).

**Krok 4. Obsługa nierównowagi**

To osobna oś eksperymentu, na 2–3 najlepszych modelach z kroku 3. Porównujesz cztery strategie z notatek:

1. brak korekty;
2. `class_weight="balanced"`;
3. undersampling klasy `none`;
4. SMOTE.

Resampling robisz **tylko na foldach treningowych**, wewnątrz `Pipeline` z biblioteki `imblearn`. Fold walidacyjny i testowy zachowują prawdziwe proporcje.

**Krok 5. Wybór progu decyzyjnego (threshold moving)**

Domyślny próg 0,5 nie jest optymalny, gdy FN kosztuje więcej niż FP. Z walidacji krzyżowej bierzesz prawdopodobieństwa „out-of-fold” (każdy wafel z foldów 1–4 ma prognozę z modelu, który go nie widział) i wybierasz próg, który maksymalizuje F2 albo daje np. recall ≥ 95% przy możliwie wysokiej precision. Rysujesz krzywą PR z zaznaczonym wybranym punktem. **Progu nigdy nie dobiera się na foldzie 0.**

**Krok 6. Wybór najlepszego modelu**

Porównujesz średnią ± odchylenie F2 z 4 foldów. Do uzasadnienia, czy różnice są realne, możesz użyć ANOVA i testu Tukeya z notatek. Przy 4 foldach test ma małą moc, więc warto to zaznaczyć jako ograniczenie.

**Krok 7. Końcowa ocena na foldzie 0**

Najlepszy model z wybranym progiem, uruchomiony raz. Wynik:

- macierz pomyłek;
- krzywa PR i ROC;
- tabela metryk.

**Krok 8. Analiza błędów**

To najciekawsza część dla prowadzącego. Liczysz **recall osobno dla każdego typu wady**, czyli jaki odsetek wafli Scratch, Loc, Center itd. detektor wykrył. Z analizy cech spodziewamy się, że najczęściej przeoczony będzie Scratch, bo jego gęstość wad wygląda jak `none`. Do tego ważność cech z Random Forest. Jeśli wysoko wyjdzie `geom_major_axis` (długość największego skupiska wad), masz spójny wniosek łączący analizę cech z wynikami.
Sprawdzamy jakie typy wady najczęściej pomija: "To jest **analiza błędów modelu binarnego**: odpowiada na pytanie „których defektów mój detektor nie zauważa?”, a nie „jaki to defekt?”."

### Kolejność pracy

1. Krok 1 i model „zawsze 0”: kilka linijek, a od razu masz pierwszy wynik do artykułu.
2. Wspólny moduł danych (`wafer_dataset.py`), żeby kod się nie powtarzał.
3. Kroki 3–6: główna część eksperymentów.
4. Krok 7 i 8: ocena i analiza.
