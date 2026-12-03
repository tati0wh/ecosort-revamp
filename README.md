# EcoSort — Lakehouse de triagem de resíduos (revamp)

[![CI](https://github.com/tati0wh/ecosort-revamp/actions/workflows/ci.yml/badge.svg)](https://github.com/tati0wh/ecosort-revamp/actions/workflows/ci.yml)

> **Este repositório é um fork** de [leonardoamaral90/uniceub_ecosort_eng216](https://github.com/leonardoamaral90/uniceub_ecosort_eng216), projeto desenvolvido por **Tatiana** e **Leonardo Amaral** na disciplina ENG216 do UniCEUB (2026).
> O revamp é um trabalho de portfólio de engenharia de dados feito por Tatiana ([@tati0wh](https://github.com/tati0wh)), com autorização do Leonardo.
> O estado do projeto antes do revamp está preservado na tag `v1.0-original` e todo o histórico de commits foi mantido.

## Em 30 segundos

Um lakehouse de triagem de resíduos que **classifica fotos de lixo com um modelo de visão computacional real**, em lote e em tempo real, e trata a qualidade desse modelo como qualidade de dados: mede, monitora, alerta e manda para revisão humana o que não deve seguir sozinho. Roda inteiro no Docker, com uma linha de configuração para gravar no Amazon S3 em vez do storage local.

| | |
|---|---|
| **Dados** | 12.259 fotos de 10 classes ([Kaggle](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2)), split 70/15/15 por hash, sem vazamento entre treino e teste |
| **Modelo** | EfficientNet-B0 (transfer learning, GPU gratuita do Kaggle), exportado para ONNX e executado em CPU: **95,9% de acurácia** no teste |
| **Revisão humana** | 12% das previsões vão para revisão; das que seguem direto, **99,3% estão certas**, e **nenhuma bateria escapa** |
| **Batch × streaming** | o mesmo modelo nos dois caminhos: **0 previsões diferentes** para as mesmas fotos |
| **Engenharia** | 179 testes automatizados, 6 jobs de CI, infraestrutura AWS em Terraform (24 recursos), credenciais só temporárias |
| **Custo** | US$ 0 cobrado (plano Free da AWS; tudo o mais roda local) |

### Arquitetura

```mermaid
flowchart LR
    kaggle["Dataset Kaggle<br/>12.259 fotos"] --> batch["Ingestão batch<br/>manifesto e split"]
    cams["Câmeras simuladas"] -->|residuos-eventos| rp[("Redpanda")]
    rp --> clf["Classificador<br/>em tempo real"]
    clf -->|residuos-classificados| writer["Gravador<br/>da Bronze"]
    clf -.->|foto ilegível| dlq["Fila de erros<br/>DLQ"]
    model["Modelo ONNX<br/>GitHub Release + SHA-256"] --> inf["Inferência batch"]
    model --> clf
    batch --> bronze[("Bronze")]
    writer --> bronze
    bronze <--> inf
    bronze --> spark["Spark<br/>contrato e deduplicação"]
    spark --> ge{"Great Expectations<br/>quality gate"}
    ge --> silver[("Silver")]
    silver --> dbt["dbt<br/>regras de negócio e<br/>métricas do modelo"]
    dbt --> gold[("Gold / DuckDB")]
    gold --> bi["Metabase"]
    gold --> fila["Fila de revisão<br/>humana"]
```

O Prefect orquestra o pipeline; Bronze, Silver e Gold ficam no SeaweedFS local ou no Amazon S3 (etapa 9).

| Camada | Ferramentas |
|---|---|
| Streaming | Redpanda, `confluent-kafka` |
| Processamento | PySpark, Delta Lake |
| Qualidade | Great Expectations (quality gate da Silver), testes do dbt (incluindo alertas do modelo) |
| Transformação | dbt + DuckDB |
| ML | PyTorch (treino no Kaggle), ONNX Runtime (inferência em CPU) |
| Orquestração | Prefect |
| Storage | SeaweedFS (local) ou Amazon S3 |
| Infraestrutura | Terraform, AWS (S3, IAM, Budgets) |
| CI | GitHub Actions |
| BI | Metabase |

### Os aprendizados que mais valeram

Cada etapa tem a sua seção no [diário](#diário-das-etapas-decisões-e-aprendizados), com as decisões e os erros encontrados. Os que eu levaria para qualquer projeto:

1. **Número bom demais se investiga antes de se comemorar.** A acurácia de 100% no streaming tinha 1,5% de chance de acontecer; a conferência com o batch mostrou que era sorte, não bug (etapa 6b).
2. **Os piores erros são os silenciosos.** A versão do dataset era escolhida pela ordem das pastas; uma coluna toda vazia mudava de tipo; os alertas do dbt estavam numa pasta que ele não lê. Nenhum dava erro. Por isso os testes importantes foram conferidos quebrando o código de propósito, para ver se falhavam (etapas 6a e 7).
3. **A validação escolhe, o teste confirma.** O limiar da regra da bateria (0,05) saiu da validação; o 0,10, que parecia perfeito no teste, estava ajustado à única foto que precisava pegar (etapa 7).
4. **Medir no lugar certo.** A fila de revisão do dataset inteiro tem 4,6% das fotos; a taxa real para fotos novas é 12%. Dimensionar a equipe pela primeira estimativa erraria por 2,6 vezes (etapa 7).
5. **Confirmar a escrita antes de confirmar a leitura.** O offset só é confirmado depois que o resultado foi gravado ou publicado; a repetição que isso pode causar é removida pelo `event_id` na Silver (etapas 2 e 6b).
6. **Ler a documentação atual antes do tutorial.** A conta AWS nova não tem usuário root e usa credenciais temporárias; o plano de segurança mudou antes de qualquer recurso ser criado (etapa 8).
7. **Permissão mínima se prova.** A role do pipeline tentando listar os buckets da conta ou criar um bucket recebe `AccessDenied` da própria AWS (etapa 9).
8. **Dependências somem.** O MinIO saiu do Docker Hub e o projeto original parou de rodar; versão fixada não protege contra a remoção da imagem (etapa 0).

## Original × Revamp

| Tema | Projeto original (Tatiana e Leonardo) | Revamp (Tatiana) |
|---|---|---|
| Classificação das imagens | **Simulada**: `predicted_class` = classe verdadeira e `confidence` sorteada entre 0,72 e 0,99 (streaming) ou fixa em 1,0 (batch) | Modelo de visão computacional real (EfficientNet-B0), treinado com GPU gratuita e executado em CPU com ONNX, no batch e num serviço de streaming |
| Qualidade | Great Expectations sobre a Silver; testes dbt básicos | Contrato de dados; qualidade do modelo na Gold (acurácia, matriz de confusão, monitoramento diário); fila de revisão humana; alertas no dbt |
| Streaming | Kafka + Zookeeper (Confluent 7.6) e `kafka-python` | Redpanda, classificador em tempo real com fila de erros, commit de offset só depois de gravar e teste de integração no CI |
| Armazenamento | MinIO local (compatível com S3) | SeaweedFS local (o MinIO saiu do Docker Hub) ou Amazon S3, com infraestrutura em Terraform, permissão mínima e alerta de orçamento |
| Engenharia | Sem testes automatizados nem CI | 179 testes, 6 jobs de CI, idempotência, contrato de dados e configuração validada no início |

## Roteiro do revamp

| Etapa | Tema | Status |
|---|---|---|
| 0 | Fork, linha de base reproduzível e atribuição | ✅ concluída |
| 1 | Testes (pytest, ruff) e CI com GitHub Actions | ✅ concluída |
| 2 | Redpanda no lugar de Kafka + Zookeeper | ✅ concluída |
| 3 | Contrato de dados (`true_class` × `predicted_class`) e idempotência | ✅ concluída |
| 4 | Preparação do dataset para ML: deduplicação e split determinístico | ✅ concluída |
| 5 | Treino do modelo (Kaggle Notebooks) e exportação para ONNX | ✅ concluída |
| 6 | Modelo dentro do pipeline (6a batch, 6b streaming) | ✅ concluída |
| 7 | Qualidade do modelo como qualidade de dados + revisão humana | ✅ concluída |
| 8 | Fundação na AWS com Terraform (orçamento, S3, IAM) | ✅ concluída |
| 9 | Lakehouse no Amazon S3 (opcional, ligado por configuração) | ✅ concluída |
| 10 | Fechamento: arquitetura, custos e aprendizados | ✅ concluída |

## Como executar (revamp)

Pré-requisitos: Docker Desktop. Credenciais do Kaggle são opcionais; sem elas, o pipeline gera uma amostra sintética.

```powershell
Copy-Item .env.example .env
docker compose up --build
```

| Serviço | URL |
|---|---|
| SeaweedFS (navegar pelos buckets em `/buckets`) | http://localhost:8888 |
| Redpanda Console (tópicos, mensagens e grupos) | http://localhost:8086 |
| Prefect UI | http://localhost:4200 |
| Great Expectations Data Docs | http://localhost:8088 |
| Metabase | http://localhost:3000 |

Na primeira execução, o pipeline baixa o modelo (16 MB, do GitHub Release) e classifica todas as imagens do dataset uma vez; com as 12 mil imagens reais, isso leva alguns minutos na CPU. Nas execuções seguintes, só imagens novas são classificadas.

Para ver o streaming rodando sem parar (câmeras → classificador → Bronze), suba também o perfil `streaming`: `docker compose --profile streaming up`. As mensagens de cada tópico aparecem no Redpanda Console.

Para gravar no Amazon S3 em vez do SeaweedFS, veja a [etapa 9](#etapa-9--lakehouse-no-amazon-s3); a infraestrutura está em `infra/terraform/` (etapa 8).

Na primeira vez, se for usar os serviços de streaming avulsos (`--profile streaming`), construa a imagem antes com `docker compose build pipeline`.

### Testes e lint (sem Docker)

Os testes de unidade rodam direto no Windows, num ambiente virtual com poucas dependências:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
ruff check .
pytest -m "not integration"
```

Os testes marcados como `pesado` (Spark, Great Expectations e dbt) precisam de Java e das dependências do Docker; no Windows eles aparecem como *skipped* e rodam no CI.

Os testes de integração precisam de um Redpanda rodando. Com a stack no ar:

```powershell
$env:ECOSORT_TEST_KAFKA_BOOTSTRAP = "localhost:29092"
pytest -m integration -v
```

O mesmo roda no GitHub Actions a cada push (`.github/workflows/ci.yml`), em 6 jobs: lint e testes de unidade; treino do modelo num teste rápido em CPU (e o modelo publicado, conferido pelo SHA-256); Spark, Great Expectations e dbt de ponta a ponta (Bronze → Gold); integração contra um Redpanda descartável; validação do `docker-compose.yml`; e `terraform fmt` e `validate`, sem credenciais da AWS.

As instruções do projeto original estão preservadas mais abaixo como registro histórico; onde divergirem, valem as desta seção.

## Diário das etapas: decisões e aprendizados

Uma seção por etapa, na ordem em que foram feitas: o que mudou, por quê, e o que deu errado no caminho.

### Etapa 0 — Fork e linha de base

- **Fork em vez de repositório novo:** o selo "forked from" deixa a origem do projeto explícita e preserva o histórico e a autoria de cada commit. A troca é que commits em forks não contam no gráfico de contribuições do GitHub, o que é um detalhe menor perto da transparência.
- **Tag `v1.0-original`:** congela o ponto de partida. Qualquer pessoa pode comparar o antes e o depois com `git diff v1.0-original`.
- **Remote `upstream`:** aponta para o repositório do Leonardo, caso ele publique algo novo que valha trazer.
- **`.gitattributes` com `eol=lf`:** no Windows, o Git pode converter arquivos para CRLF no checkout. Um `run_pipeline.sh` com CRLF quebra dentro do container Linux (`bash\r: No such file or directory`). O arquivo força LF para scripts e código, independente da configuração de quem clonar.
- **MinIO → SeaweedFS:** ao tentar rodar a linha de base, o `docker compose up` falhou com `pull access denied for minio/minio, repository does not exist`. O MinIO deixou de publicar imagens da edição comunitária e, em 2026, removeu `minio/minio` e `minio/mc` do Docker Hub. O projeto original, portanto, não roda mais como estava. Troquei pelo SeaweedFS, que é mantido, open source (Apache 2.0) e compatível com a API do S3: o código Python (boto3) não mudou, só o endereço. O container `minio-init` saiu porque o próprio pipeline já cria os buckets (`ensure_buckets`), e com ele saiu o download anônimo do bucket `gold`. Aprendizado: imagens de terceiros são dependências que podem sumir; versão fixada não protege contra a remoção do repositório.
- **Problemas encontrados na leitura do código original** (serão tratados nas próximas etapas):
  - verdade e previsão misturadas numa única coluna `class_label` na Silver, o que impede medir acertos;
  - reexecutar o pipeline duplica os registros batch (novo `batch_id` e `event_timestamp` a cada execução escapam do `dropDuplicates`);
  - Spark e dbt leem do disco local; o object storage recebe cópias, não é a fonte de leitura;
  - README cita versões do Metabase diferentes das do Dockerfile, e o dashboard não está versionado.

### Etapa 1 — Rede de segurança: testes, lint e CI

- **Por que testes antes de mudar qualquer coisa:** as próximas etapas mexem em regras de negócio (reciclabilidade, contrato de dados). Os testes registram o comportamento atual; se uma mudança quebrar algo sem querer, o CI avisa. Para conferir que os testes pegam erros de verdade, coloquei `battery` como reciclável de propósito: dois testes falharam.
- **O que é testado (52 testes):** normalização de classes e aliases, regra de reciclabilidade, leitura de variáveis de ambiente, descoberta das pastas do dataset, geração da amostra sintética e a lógica de download do Kaggle. O download é testado com um `subprocess.run` falso (*monkeypatch*): o teste confere o comando que seria chamado sem acessar a internet.
- **Testes de unidade ficam fora do Docker:** `requirements-dev.txt` tem só pytest, ruff e Pillow. Spark, Kafka e dbt continuam no Docker. Assim o CI roda em segundos e os testes rodam no Windows sem instalar Java.
- **Isolamento:** todo arquivo criado pelos testes vai para uma pasta temporária (`tmp_path`) e nenhum teste lê credenciais reais do Kaggle da máquina.
- **Ruff com regras escolhidas** (`pyproject.toml`): erros reais (pyflakes), estilo básico, ordem dos imports e armadilhas comuns (bugbear). A correção automática removeu dois imports sem uso e reorganizou um bloco de imports; nenhuma lógica mudou. Linhas longas e formatação automática (`ruff format`) ficaram para depois, para não gerar um diff gigante agora.
- **Uma imagem Docker para todos os serviços Python:** antes, `prefect-server`, `pipeline`, `kafka-producer` e `kafka-consumer` tinham `build:` cada um, e o Docker gerava uma cópia da imagem (vários GB) para cada. Na linha de base isso contribuiu para lotar o disco. Agora só o `pipeline` constrói `ecosort-app:local` e os outros reaproveitam (`pull_policy: never`).
- **Achado:** os valores padrão de `Settings` (`config.py`) são lidos das variáveis de ambiente **no momento do import**, não quando `Settings()` é criado. Mudar uma variável depois do import não tem efeito. Os testes contornam passando os caminhos no construtor; a correção fica para a etapa do contrato de dados.

### Etapa 2 — Redpanda no lugar de Kafka + Zookeeper

- **Um container no lugar de dois:** o Redpanda implementa o protocolo do Kafka num único binário, sem Zookeeper (que coordenava os brokers do Kafka antigo). Para o código, nada muda: ele continua falando "Kafka". A sugestão já estava no `docs/06-consideracoes.md` do projeto original. A imagem vem do registro da própria Redpanda (`docker.redpanda.com`), e não do Docker Hub, para não repetir o problema do MinIO.
- **Dois endereços do broker:** containers usam `redpanda:9092`; programas no Windows usam `localhost:29092`. O broker precisa anunciar o endereço certo para cada lado (`--advertise-kafka-addr`), senão o cliente conecta no primeiro e se perde no segundo. As portas 19092 e 8085 ficaram livres para o brechó; o Console deste projeto fica na 8086.
- **`kafka-python` → `confluent-kafka`:** o `kafka-python` 2.0.2 era de 2020. O `confluent-kafka` usa a librdkafka, o cliente em C mantido pela Confluent. O produtor agora tem idempotência ligada (`enable.idempotence`): um reenvio após falha de rede não vira mensagem duplicada no broker.
- **Lógica separada do transporte:** `streaming/events.py` monta, serializa e enriquece eventos sem saber que Kafka existe; `streaming/transport.py` é o único arquivo que importa `confluent_kafka`. O produtor e o consumidor recebem suas dependências por parâmetro (*injeção de dependência*), então os testes usam um produtor e um consumidor falsos (`tests/fakes.py`), um relógio controlado e uma semente fixa para o sorteio.
- **Bug corrigido: o consumidor relia o tópico inteiro.** No original, cada execução criava um grupo novo (`ecosort-consumer-<timestamp>`) lendo desde o início, então pegava eventos antigos em vez dos recém-publicados. Agora o grupo é fixo (`KAFKA_CONSUMER_GROUP`) e o broker guarda até onde ele já leu.
- **Garantia "pelo menos uma vez":** o commit automático foi desligado; o offset só é confirmado depois que o lote foi gravado na Bronze. Se a gravação falhar, nada é confirmado e as mensagens são relidas na próxima execução; duplicatas são removidas na Silver pelo `event_id`. Um teste garante essa ordem: invertendo commit e gravação de propósito, ele falha.
- **Tópico criado explicitamente** (3 partições) em vez de depender da criação automática, e o nome do arquivo Parquet de cada lote passou a ter microssegundos para dois lotes no mesmo segundo não se sobrescreverem.
- **Teste de integração no CI:** um job sobe um Redpanda descartável e roda produtor e consumidor de verdade: 10 eventos vão e voltam, o mesmo grupo não relê as mensagens antigas, e só as novas chegam depois.
- **Ainda simulado:** a classificação continua sendo a classe verdadeira com confiança sorteada. Um teste documenta isso de propósito; ele será trocado na etapa 6, quando entrar o modelo.

### Etapa 3 — Contrato de dados e idempotência

- **Verdade separada da previsão.** No original, a Silver tinha uma coluna `class_label` preenchida ora com a classe real, ora com a "previsão" (`coalesce(class_label, predicted_class)`). Agora o contrato (`src/ecosort/contract.py`) tem `true_class` (o gabarito, vindo da pasta do dataset) e, separados, `predicted_class`, `confidence`, `model_version` e `is_correct`. É o que vai permitir medir o modelo na etapa 7. O Spark, o Great Expectations e os testes do dbt seguem a mesma lista de colunas.
- **Sem previsão inventada.** O batch gravava `confidence = 1.0` sem modelo nenhum. Agora a previsão do batch fica vazia, e o streaming marca a sua como `model_version = "simulacao-v0"`. Um dado falso com cara de verdadeiro é pior do que um dado ausente.
- **Chave única por linha (`record_id`).** É o `image_id` no batch (hash do caminho da imagem, o mesmo algoritmo do original, com teste que garante isso) e o `event_id` no streaming. O `image_id` do streaming passou a ser o da imagem, e não o do evento, então dá para cruzar observações da mesma imagem.
- **Bug corrigido: rodar o pipeline duas vezes duplicava a Silver.** Cada execução tinha um `batch_id` e um `event_timestamp` novos, e o `dropDuplicates` não reconhecia as linhas repetidas. Agora a Bronze continua guardando o histórico de cada execução (só acréscimo), e a Silver mantém uma linha por `record_id`, a da ingestão mais recente (*window function* com `row_number`). Um teste roda a ingestão duas vezes: a Bronze fica com 100 linhas e a Silver com 50.
- **Imagens guardadas uma vez só.** O original copiava e reenviava ao storage as 12 mil imagens a cada execução, numa pasta nova por `batch_id`. Agora o caminho depende só da imagem (`images/<classe>/<image_id>.jpg`): o que já existe não é copiado nem reenviado.
- **Regra de negócio em seed do dbt.** `dbt/seeds/classes_residuos.csv` diz, para cada classe, o nome de exibição, se é reciclável e o destino (coleta seletiva, logística reversa, compostagem, reuso/doação ou aterro). É a fonte única: o dbt carrega a seed no banco, e o Python (`class_map.py`) lê o mesmo arquivo. A Silver guarda só fatos; um modelo intermediário (`int_residuos_classificados`) aplica as regras, e os modelos gold leem dele.
- **Testes do dbt que protegem o contrato:** `record_id` único, classe real e prevista existentes na seed (`relationships`), `model_version` obrigatória quando há previsão. Para conferir, apaguei uma classe da seed: o `dbt build` falhou.
- **Spark sem UDF em Python.** A normalização das classes virou funções nativas do Spark (`lower`, `regexp_replace`, `create_map`). Uma UDF em Python manda cada linha da JVM para um processo Python e de volta; além de lento, exigia que os workers enxergassem o pacote `ecosort`.
- **Transformação separada da leitura e da gravação.** `to_silver`, `deduplicate` e `build_silver_frame` recebem e devolvem DataFrames, então são testadas com um Spark local, sem Delta nem object storage. Um job novo no CI roda esses testes e um de ponta a ponta: Bronze → Silver → Great Expectations → `dbt build` → Gold.
- **`config.py` corrigido:** cada campo de `Settings` agora lê o ambiente quando o objeto é criado (`default_factory`), e não no import do módulo.

### Etapa 4 — Preparação do dataset para o modelo

- **Vazamento de dados é um problema de engenharia.** Um modelo avaliado com imagens que viu no treino parece melhor do que é. A causa mais comum são duplicatas: a mesma foto cai no treino e no teste. Por isso, antes de treinar, cada imagem passa por um manifesto (`ml/split_manifest.csv`) com o hash SHA-256 do conteúdo, o tamanho e uma decisão:
  - `ok`: entra no treino, na validação ou no teste;
  - `duplicada`: cópia exata de outra imagem da mesma classe; fica só uma (a de menor caminho, regra fixa);
  - `rotulo_conflitante`: o mesmo conteúdo aparece em classes diferentes; todas as cópias saem, porque não dá para saber qual rótulo está certo;
  - `ilegivel`: o arquivo não abre como imagem.
- **Split pelo hash do conteúdo** (70/15/15): os 8 primeiros dígitos do SHA-256 viram um número de 0 a 99, e a faixa decide o split. Isso dá três garantias: (1) rodar de novo gera a mesma divisão; (2) imagens novas no dataset não mudam o split das antigas; (3) cópias idênticas têm o mesmo hash e nunca ficam em splits diferentes. O preço é que as proporções por classe são aproximadas; o relatório (`ml/split_report.json`) mostra os percentuais de cada classe para conferir.
- **O split é versionado no Git.** O treino (etapa 5) e o pipeline usam o mesmo arquivo, e qualquer mudança na divisão aparece num diff.
- **As câmeras só mostram imagens de teste.** O produtor de streaming filtra o inventário pelo manifesto. Quando o modelo entrar no pipeline (etapa 6), ele vai classificar fotos que nunca viu, como aconteceria numa esteira de verdade.
- **Bug corrigido: a amostra sintética impedia o download real.** Sem credenciais, o pipeline gera 50 imagens de amostra; depois, mesmo com credenciais, ele achava "dataset já encontrado" e nunca baixava o real. Agora a amostra é marcada com um arquivo (`_AMOSTRA_SINTETICA.txt`) e é trocada pelo dataset real quando há credenciais.
- **Resultado no dataset real** (`ml/split_report.json`): os 12.259 arquivos ficaram `ok`: nenhuma duplicata exata, nenhum rótulo conflitante e nenhuma imagem ilegível. O split ficou em 8.524 / 1.871 / 1.864 (69,5% / 15,3% / 15,2%); por classe, o teste variou de 13,9% (biological, trash) a 17,6% (battery). O relatório também mostrou um **desbalanceamento de 4×** entre a maior classe (clothes, 1.892 imagens) e a menor (trash, 453), o que orientou a avaliação do modelo na etapa 5.
- **Limite conhecido:** só duplicatas **exatas** (mesmos bytes) são detectadas. A mesma foto redimensionada ou recomprimida tem outro hash; detectar isso exigiria um hash perceptual, que fica como melhoria futura.

### Etapa 5 — Treino do modelo

**Resultado** (teste com 1.864 imagens nunca vistas no treino nem na escolha do modelo): **acurácia 95,9%, F1 macro 0,949**. Detalhes em [`ml/modelo/model_card.md`](ml/modelo/model_card.md).

| Classe | Imagens | Precisão | Recall | F1 |
|---|---|---|---|---|
| battery | 133 | 0,985 | 0,977 | 0,981 |
| biological | 97 | 0,960 | 0,990 | 0,975 |
| cardboard | 201 | 0,946 | 0,955 | 0,950 |
| clothes | 292 | 1,000 | 0,979 | 0,990 |
| glass | 263 | 0,966 | 0,966 | 0,966 |
| metal | 132 | 0,899 | 0,947 | 0,923 |
| paper | 206 | 0,955 | 0,917 | 0,936 |
| plastic | 249 | 0,967 | 0,944 | 0,955 |
| shoes | 228 | 0,987 | 0,991 | 0,989 |
| trash | 63 | 0,775 | 0,873 | 0,821 |

![Matriz de confusão no teste](ml/modelo/confusion_matrix.png)

**Decisões**
- **Código versionado, notebook fino.** O treino está em `ml/training/train.py`; o notebook do Kaggle só clona o repositório e chama o script. O código é testado no CI (um *smoke test* treina 2 épocas na CPU com um dataset sintético) e o commit usado fica registrado na saída do notebook.
- **GPU gratuita do Kaggle** (Tesla T4): 9,2 minutos de treino, dentro da cota semanal de 30 horas. O dataset fica anexado ao notebook, sem download.
- **Transfer learning em duas fases** com EfficientNet-B0 pré-treinada no ImageNet: 3 épocas treinando só a camada final (F1 macro na validação chegou a 0,85), depois a rede toda com taxa de aprendizado menor (chegou a 0,958). Parada antecipada após 4 épocas sem melhora.
- **Pesos por classe (1/√frequência)** na função de perda, para o desbalanceamento de 4× não deixar `trash` de lado.
- **Validação escolhe, teste confirma.** A melhor época foi escolhida pelo F1 macro na validação (0,958); o teste foi usado uma vez, no fim (0,949). A diferença pequena indica que a escolha não "decorou" a validação.
- **ONNX** para o pipeline: roda na CPU com o `onnxruntime`, sem PyTorch na imagem Docker. A exportação é conferida contra o PyTorch (diferença máxima de 8,8e-06 nos logits) e aceita lotes de qualquer tamanho. O código escolhe o exportador conforme a versão do PyTorch, porque não controlamos a versão do Kaggle.
- **Modelo no GitHub Release, não no Git** (ver [`ml/modelo/README.md`](ml/modelo/README.md)).

**O que os erros dizem**
- `trash` é o ponto fraco, sobretudo na **precisão** (0,775): o modelo chama de "lixo comum" coisas que não são (9 papéis, 3 plásticos, 2 papelões). É a classe "resto", sem aparência típica.
- As confusões fazem sentido visualmente: plástico → vidro (9; garrafas transparentes), papel → lixo (9), papelão → papel (5).
- Os erros têm custos diferentes: 22 recicláveis foram previstos como não recicláveis (material que deixa de ser reciclado) e 17 não recicláveis como recicláveis (contaminação da coleta seletiva). **Uma bateria foi prevista como lixo comum**: o erro mais grave para o negócio.

**Confiança e calibração (base da etapa 7)**
- O modelo é **subconfiante**: confiança média de 0,906 para uma acurácia de 0,959 (ECE 0,055), efeito do *label smoothing*. É o lado seguro do erro: manda para revisão mais do que precisaria.
- A confiança separa bem acertos (média 0,92) de erros (0,59). Com um limiar de 0,80, 88,5% das previsões seriam aceitas automaticamente com 99,3% de acerto, e 11,5% iriam para revisão humana.
- **Um limiar único não basta:** a bateria prevista como lixo tinha confiança 0,86 e passaria por um limiar de 0,80. Classes perigosas precisam de regra própria, o que exige guardar a probabilidade de cada classe, e não só a vencedora.

**Limitações** (também no model card): as fotos do dataset são padronizadas, com um objeto por foto e sem as condições de uma esteira real (luz, sujeira, sobreposição); o desempenho em produção tende a ser menor. Só duplicatas exatas foram removidas.

### Etapa 6a — Modelo no pipeline batch

**O que mudou:** depois da ingestão batch, uma tarefa nova do Prefect (`classify_batch`) classifica as imagens da Bronze com o modelo da etapa 5. As previsões vão para `bronze/predictions/<model_version>/` e o Spark as junta às linhas batch da Silver. Agora a Gold tem, para cada imagem, a classe real **e** a prevista, com confiança, probabilidade de cada classe e versão do modelo.

**Decisões**
- **O Git guarda um ponteiro, não o modelo.** `ml/modelo/release.json` tem a versão, a URL do arquivo no GitHub Release e o SHA-256 esperado. Na primeira execução o pipeline baixa o `.onnx` para `/data/models`, confere o hash e só então o usa; nas seguintes, usa o arquivo em cache (conferindo o hash de novo). Arquivo corrompido ou trocado é recusado, não usado. Trocar de modelo é mudar um arquivo de 4 linhas, e a troca aparece num diff.
- **O mesmo pré-processamento do treino, provado por teste.** O pipeline não tem PyTorch: redimensiona e normaliza com Pillow e NumPy. Se isso divergir do `torchvision` do treino (*training-serving skew*), o modelo recebe imagens diferentes das que aprendeu e erra sem dar erro nenhum. Um teste compara as duas versões, pixel a pixel, em imagens de tamanhos diferentes (diferença 0,0). Para conferir que o teste pega o problema, troquei a interpolação bilinear por *nearest*: ele falhou.
- **Inferência idempotente por versão do modelo.** Imagens que já têm previsão daquela versão não são classificadas de novo; rodar o pipeline duas vezes não refaz o trabalho. Uma versão nova do modelo reclassifica tudo, e as previsões das duas versões ficam lado a lado na Bronze, o que vai permitir comparar modelos.
- **Probabilidade de todas as classes** (`class_probabilities`, JSON) além da vencedora. É o que a etapa 5 mostrou ser necessário: a regra da etapa 7 para baterias vai olhar `P(battery)` mesmo quando a classe prevista é outra.
- **Coluna `split` na Silver** (`train`/`val`/`test`, vinda do manifesto). As imagens de treino o modelo já viu; só as de teste medem o modelo de verdade. Sem essa coluna, a acurácia do dashboard seria otimista sem ninguém perceber. O streaming publica só imagens de teste, então seus eventos saem marcados como `test`.
- **Modelo de teste de 353 bytes.** Os testes de unidade usam um ONNX minúsculo, versionado em `tests/fixtures/` (gerado por um script ao lado), que "classifica" pela cor dominante. Assim o CI testa download, conferência do hash, inferência e junção na Silver em segundos e sem internet. O modelo real é testado à parte (marcador `treino`): baixa o arquivo do Release e confere o hash.

**Bugs encontrados no caminho**
- **Coluna toda vazia muda de tipo.** O consumidor gravava `predicted_class` nula como coluna sem tipo; o Spark a lia como número e, ao juntar com lotes que têm texto, quebraria a leitura. Agora as colunas de texto são gravadas sempre como texto (`bronze_frame`).
- **Leitura da Bronze reclamava de coluna duplicada** (`batch_id` no arquivo e no nome da pasta). Agora a leitura é recursiva com junção de schemas (`recursiveFileLookup`, `mergeSchema`).
- **A versão do dataset era escolhida por acaso.** O dataset do Kaggle traz as mesmas 12.259 fotos em três pastas (`original`, `standardized_256` e `standardized_384`), e o log dizia "36.777 imagens". O código procurava as pastas de classe em todas elas, e a última encontrada vencia: `standardized_384` só era a escolhida por causa da ordem em que o sistema de arquivos lista as pastas. Se essa ordem mudasse, o pipeline leria outra versão, os caminhos deixariam de bater com o manifesto e tudo ficaria sem `split`, sem erro nenhum. Agora a versão é explícita (`DATASET_VARIANT`), uma classe em duas pastas é erro, o log conta só as imagens usadas, e um teste garante que o manifesto e o código usam a mesma versão. De quebra, a listagem do dataset na ingestão caiu de 6 min 40 s para 48 s, porque as outras duas pastas deixaram de ser varridas.
- **Conflito de dependências:** o pacote `onnx`, usado para gerar o modelo de teste, exigia uma versão do `protobuf` incompatível com o dbt. Ele saiu do ambiente; o arquivo gerado foi versionado.

**Streaming:** nesta etapa a previsão das câmeras ainda era sorteada (`simulacao-v0`); a etapa 6b trocou isso pelo modelo.

### Etapa 6b — Classificação em tempo real no streaming

**O que mudou:** a câmera só fotografa. Um serviço novo (`streaming/classifier_service.py`) lê cada evento, classifica a foto com o mesmo modelo do batch e publica o resultado em outro tópico, de onde o gravador da Bronze lê.

```
câmeras ──► residuos-eventos ──► classificador ──► residuos-classificados ──► gravador da Bronze
                                       │
                                       └──► residuos-eventos-dlq (o que não deu para classificar)
```

**Decisões**
- **Um tópico por estágio.** O evento cru e o evento classificado ficam em tópicos separados. Dá para reclassificar tudo com um modelo novo relendo `residuos-eventos` com outro grupo de consumidores, sem mexer nas câmeras; e o Redpanda Console mostra a entrada e a saída do modelo lado a lado.
- **Publicar, esperar a confirmação, e só então confirmar a leitura.** O classificador publica o lote, espera o broker confirmar (`flush`) e só depois faz o commit do offset de leitura. Se a publicação falhar, nada é confirmado e o lote é classificado de novo. É a mesma garantia "pelo menos uma vez" da etapa 2, agora com dois tópicos. Um teste inverte a ordem de propósito: 5 testes falham.
- **Fila de erros (*dead-letter queue*).** Foto inexistente, ilegível ou mensagem corrompida não trava o serviço: o evento vai para `residuos-eventos-dlq` com o motivo, a leitura é confirmada e o serviço segue. Sem isso, uma única mensagem ruim faria o serviço cair e reler a mesma mensagem para sempre.
- **O caminho da foto vem de uma mensagem, então é conferido.** O classificador só abre arquivos dentro da pasta do dataset; `../../etc/passwd` vai para a fila de erros.
- **Lotes pequenos.** As fotos que chegam juntas (até 32, ou o que chegou em 2 segundos) vão numa chamada só ao modelo.
- **Considerado e não usado: transações do Kafka (*exactly-once*).** Elas tornariam "ler, classificar e publicar" atômico, mas a gravação na Bronze acontece fora do Kafka de qualquer jeito, e a Silver já remove repetições pelo `event_id`. A complexidade extra não compraria nada aqui.
- **Fim da previsão sorteada.** Eventos antigos com `simulacao-v0` continuam na Bronze, porque o evento aconteceu; a Silver descarta só a previsão falsa deles. Na primeira execução, o classificador (grupo novo) relê o histórico ainda guardado no tópico e reclassifica esses eventos com o modelo: a Silver fica com a versão mais recente de cada um.

**Bug evitado antes de acontecer:** no modo do pipeline, o classificador e o gravador param quando o tópico fica alguns segundos sem mensagens. Num broker de verdade, entrar no grupo e receber as partições (*rebalance*) leva alguns segundos; se a contagem começasse no segundo zero, eles desistiriam antes da primeira mensagem. Com o broker falso dos testes isso nunca aparece. Agora há um tempo de partida (10 s) antes de contar a ociosidade, e um teste com um consumidor "lento" garante isso.

**Conferência no pipeline real:** na primeira execução, os 100 eventos do streaming (75 antigos reclassificados e 25 novos) saíram com previsão do modelo, e a acurácia deu 100%. Com um modelo de 95,9%, acertar 100 de 100 tem chance de cerca de 1,5%, então o resultado foi investigado em vez de comemorado. Cada foto das câmeras também passou pelo batch, então dá para comparar as duas previsões da mesma foto (96 fotos distintas): **0 previsões diferentes e diferença máxima de confiança de 0,0000005** (só o arredondamento para 6 casas). O batch também acerta 100% nessas mesmas fotos: o sorteio das câmeras caiu em fotos fáceis, não é bug. Batch e streaming dão o mesmo resultado para a mesma entrada.

**Testes:** 8 de unidade com o modelo minúsculo e o broker falso, e um de integração no CI contra um Redpanda de verdade: 9 eventos das câmeras viram 9 eventos classificados na Bronze, uma foto inexistente vai para a fila de erros, e rodar o classificador de novo não reclassifica nada.

### Etapa 7 — Qualidade do modelo como qualidade de dados

**O que mudou:** o pipeline classificava, mas ninguém agia sobre a confiança. Agora cada previsão passa por regras de revisão humana, e a Gold ganhou quatro tabelas sobre o modelo, com alertas no dbt.

| Tabela | Para quê |
|---|---|
| `fct_fila_revisao` | O que precisa de alguém olhando, por prioridade: possível bateria primeiro, depois confiança baixa. Sem a classe real, porque quem revisa não a conhece. |
| `fct_qualidade_modelo` | Acurácia, taxa de revisão, acurácia do que passou sem revisão e os dois tipos de erro de reciclagem, no conjunto de teste, por versão do modelo e por origem (batch e streaming). |
| `fct_matriz_confusao` | Quantas vezes cada classe real foi prevista como cada classe. |
| `fct_monitoramento_diario` | Confiança média e taxa de revisão por dia: se mudam sem troca de modelo, os dados mudaram (*drift*). |

**As regras de revisão** (seed `parametros_revisao.csv`):
1. **Confiança abaixo de 0,80 vai para revisão.** Vem da análise da etapa 5: cerca de 88% das previsões seguem direto, com 99,3% de acerto.
2. **P(bateria) ≥ 0,05 vai para revisão, mesmo quando a classe prevista é outra.** É a regra que exigiu guardar a probabilidade de cada classe na etapa 6a.

**Como o 0,05 foi escolhido, com dados e sem olhar só para o teste:**
- No teste, o modelo errou 3 baterias. Duas tinham confiança baixa, e a regra 1 já as pega. A terceira (prevista como lixo comum, confiança 0,868) passaria direto, e tinha P(bateria) = 0,1175.
- O limiar 0,10 pegaria essa bateria com só 1 revisão extra, mas seria um número ajustado à única foto que ele precisa pegar, colado nela. É o mesmo erro que a etapa 5 evitou: a validação escolhe, o teste confirma.
- Na validação, as 5 baterias erradas tinham confiança baixa (todas pegas pela regra 1). Juntando teste e validação, a P(bateria) das 8 baterias erradas vai de 0,066 a 0,39. Com 0,10, duas ficariam abaixo; com 0,05, todas ficam acima, com folga.
- O custo do 0,05: 9 revisões extras em 1.864 fotos no teste, 6 na validação (cerca de 0,5%). Os custos dos erros são muito desiguais: bateria no lixo comum é risco de incêndio; uma revisão a mais são alguns segundos de alguém.

**Decisões**
- **Regra de negócio em seed, patamar de alerta em variável.** Os limiares de revisão decidem para onde vai cada item: são regra de negócio, ficam numa seed (versionada, visível no banco e com testes), como as classes da etapa 3. Os patamares de alerta (acurácia mínima de 0,90; acurácia do que passa sem revisão de 0,98; amostra mínima de 100) são configuração do monitoramento e ficam em `vars` do dbt.
- **Alerta, não bloqueio.** Os três testes de qualidade do modelo são `warn`: os dados estão certos, quem piorou foi o modelo, e parar o pipeline deixaria o dashboard desatualizado sem resolver nada. Como um `warn` some fácil no meio do log do dbt, o pipeline lê o `run_results.json` e repete os alertas no fim (`[qualidade] ATENÇÃO, alerta do modelo: ...`).
- **Amostra mínima.** Com poucas previsões, a acurácia oscila por acaso; os alertas de acurácia só valem a partir de 100 previsões. O alerta de bateria sem revisão não tem mínimo: uma só já é grave.
- **Batch e streaming medidos separadamente.** Se o caminho do streaming quebrar, a acurácia dele cai sozinha, e a separação mostra onde.
- **`int_residuos_classificados` virou tabela.** Como view, guardava o caminho da Silver de dentro do container e não funcionava no DBeaver (o problema encontrado na etapa 6a).
- **Fica para depois:** a revisão em tempo real no streaming (um tópico `residuos-revisao` para o operador da esteira) e a volta da resposta de quem revisou como rótulo para retreinar o modelo. As duas exigiriam implementar a mesma regra também em Python; hoje ela existe num lugar só.

**Resultado no pipeline real** (`fct_qualidade_modelo`, conjunto de teste):

| Origem | Previsões | Acurácia | Taxa de revisão | Acurácia sem revisão | Erros sem revisão | Baterias sem revisão |
|---|---|---|---|---|---|---|
| batch | 1.864 | 0,9598 | 12,0% | 99,33% | 11 | **0** |
| streaming | 100 | 1,000 | 10,0% | 100% | 0 | 0 |

- A acurácia do que passa sem revisão (99,33%) é a que a análise da etapa 5 projetou (99,3%), e a bateria que escapava agora vai para a fila.
- **Diferença de uma foto em relação ao Kaggle:** lá foram 1.788 acertos em 1.864 (0,9592); no pipeline, 1.789 (0,9598). Uma foto que estava no limite entre duas classes mudou de lado. O treino avaliou em GPU e o pipeline roda em CPU, com outra versão do Pillow: diferenças mínimas nas contas bastam para virar uma foto empatada. Na etapa 6a isso foi descrito como "a mesma acurácia"; o correto é "a mesma, a menos de 1 foto em 1.864".
- **A fila tem 566 itens em 12.384 previsões (4,6%)**: 424 por confiança baixa e 142 por possível bateria. Eu esperava perto de 12%, a taxa do teste, e errei: 70% do dataset são fotos de treino, que o modelo já viu e classifica com confiança alta. A taxa que serve para dimensionar a equipe de revisão é a do conjunto de teste (12%), não a da fila inteira. Medir no lugar errado daria uma estimativa 2,6 vezes menor.
- Dos 125 eventos de streaming, 25 são de antes da etapa 6a, sem a coluna `split`; ficam fora das métricas de teste.

**Testes:** o teste de ponta a ponta monta um caso para cada regra (acerto confiante, confiança baixa, possível bateria, erro confiante e uma bateria errada que escapa) e confere a fila, as métricas e quais alertas disparam. Mudar o limiar na seed de 0,05 para 0,20 faz o teste falhar. E foi um desses testes que pegou um erro meu: os arquivos dos alertas estavam numa pasta que o dbt não lê, e eles nunca rodariam.

### Etapa 8 — Fundação na AWS com Terraform

**O que mudou:** a infraestrutura na AWS existe como código em `infra/terraform/`. Ela tem três buckets S3 privados (bronze, silver e gold, como no SeaweedFS local), a role com permissão mínima que o pipeline vai usar na etapa 9 e um alerta de orçamento. O pipeline local continua igual: a AWS entra na etapa 9, ligada por configuração.

**A conta: a experiência nova da AWS (lançada em outubro de 2026)**
- **Plano Free:** US$ 100 de créditos, nenhuma cobrança até migrar para o plano pago. A conta fecha sozinha em 6 meses; por isso o projeto continua rodando 100% local, e a AWS é opcional. O que fica no portfólio é o código, o `terraform plan` e este README.
- **Não existe usuário root.** A dona da conta é a identidade pessoal (AWS Builder ID), protegida com MFA (passkey e app autenticador), e o login dela é pela conta Google, que também tem verificação em duas etapas.
- **Sem chave de acesso permanente.** O terminal se conecta com `aws login --profile ecosort`, que gera credenciais temporárias (renovadas pelo CLI, sessão de até 12 horas). Não existe `AWS_ACCESS_KEY_ID` em lugar nenhum: nada para vazar num commit.
- **Região fixa:** contas criadas no Brasil por esse caminho ficam em `us-east-2` (Ohio).
- **Planejei e depois corrigi:** eu tinha planejado criar um usuário IAM para o console e evitar o IAM Identity Center. A documentação da experiência nova mostrou que não há root, que usuários IAM só servem para acesso programático e que a organização é gerenciada pela AWS. O plano mudou antes de qualquer recurso ser criado. Conferir a documentação atual antes de seguir um tutorial evitou configurar coisas que nem existem nesse modelo.

**Decisões no código**
- **Um bucket por camada**, com os mesmos nomes de camada do SeaweedFS: trocar o storage na etapa 9 vira configuração. O número da conta entra no nome, porque nomes de bucket são únicos no mundo inteiro.
- **Fechado por padrão:** bloqueio de acesso público ligado, ACLs desligadas (só políticas controlam o acesso), criptografia em repouso (SSE-S3) e uma política que nega qualquer acesso sem HTTPS.
- **SSE-S3, e não uma chave própria no KMS:** a chave própria tem custo mensal e não muda nada para quem acessa este projeto.
- **Versionamento com prazo:** arquivo sobrescrito ou apagado por engano pode ser recuperado por 7 dias; depois a versão antiga expira, para o custo não crescer a cada execução (a Silver é reescrita sempre). Uploads interrompidos são limpos em 1 dia.
- **Role do pipeline com permissão mínima:** só listar os três buckets e ler, gravar e apagar arquivos neles. Nada de criar buckets, mexer em IAM ou em qualquer outro serviço. Quem assume a role usa credenciais temporárias.
- **Alerta de orçamento antes dos créditos:** o orçamento (US$ 5 por mês) mede o custo **sem** descontar os créditos (`include_credit = false`). Com os créditos descontados, a conta mostraria US$ 0 e o alerta nunca dispararia, mesmo com os créditos acabando. Avisa com 50% do gasto real e quando a previsão do mês passa do teto.
- **Restrições do plano Free levadas em conta:** a AWS aplica políticas automáticas aos projetos no plano Free. Elas liberam S3, IAM, STS e Budgets, mas negam roles no caminho `/managed/` e as classes de armazenamento Glacier. Por isso não há regra de ciclo de vida movendo arquivos para o Glacier.
- **Estado local, fora do Git:** o `terraform.tfstate` descreve a infraestrutura real (ids, nomes, a conta) e fica só na máquina, ignorado pelo Git, assim como o `terraform.tfvars` (que tem o e-mail dos alertas). Com uma pessoa só, um estado remoto no S3 (com trava no DynamoDB) seria complexidade sem ganho; numa equipe, é o primeiro passo.
- **Versões fixadas:** Terraform `>= 1.17, < 2.0` e provider AWS `~> 6.60` (instalado: 6.74.0). O `.terraform.lock.hcl` vai para o Git. Eu esperava ter de gerar as assinaturas de cada plataforma (`terraform providers lock`), para o CI (Linux) aceitar um arquivo criado no Windows. Mas o comando esgotou o disco: cada plataforma do provider ocupa centenas de MB. E nem era preciso, porque o `terraform init` já grava as assinaturas `zh:` do registro oficial, que cobrem todas as plataformas (16 no arquivo).
- **CI sem credenciais:** um job roda `terraform fmt -check` e `terraform validate` a cada push, sem acesso à AWS. Quem aplica mudanças é uma pessoa, depois de ler o `terraform plan`.

**Resultado:** o `terraform plan` mostrou `24 to add, 0 to change, 0 to destroy`: 7 peças por bucket × 3 buckets, mais a role, a política da role e o orçamento. O plano foi lido e conferido antes do `apply`, que criou as 24 peças em cerca de um minuto. Rodar o `plan` de novo depois do `apply` responde `No changes`: o código e a conta descrevem a mesma coisa.

**Detalhe do Windows:** no PowerShell, `terraform plan -out=etapa8.tfplan` falha com `Too many command line arguments`, porque o PowerShell parte o argumento no ponto. A forma certa é com aspas: `terraform plan "-out=etapa8.tfplan"`.

**Como usar** (a partir de `infra/terraform/`, com `aws login --profile ecosort` feito):
```powershell
Copy-Item terraform.tfvars.example terraform.tfvars   # e preencha o e-mail
terraform init
terraform plan "-out=etapa8.tfplan"                    # leia antes de aplicar
terraform apply "etapa8.tfplan"
```
Para desfazer tudo: `terraform destroy`. Com arquivos nos buckets, é preciso esvaziá-los antes, ou aplicar com `force_destroy_buckets = true`.

### Etapa 9 — Lakehouse no Amazon S3

**O que mudou:** o mesmo pipeline grava no SeaweedFS local (padrão) ou nos buckets S3 criados na etapa 8. A troca é por configuração, com um arquivo opcional:

| Arquivo `.env.aws` | Onde o pipeline grava |
|---|---|
| não existe | SeaweedFS local, como sempre |
| existe (copiado de `.env.aws.example`) | Amazon S3, nos buckets `ecosort-{bronze,silver,gold}-<conta>` |

**Credenciais: temporárias, da role do pipeline, sem chave em arquivo nenhum**
- O pipeline não usa as suas credenciais de administradora. Antes do `docker compose up`, o terminal gera credenciais **da role `ecosort-pipeline`**, válidas por no máximo 1 hora:
  ```powershell
  aws configure export-credentials --profile ecosort-pipeline --format powershell | Out-String | Invoke-Expression
  ```
- O docker-compose repassa as variáveis `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` e `AWS_SESSION_TOKEN` **só pelo nome**: o valor nunca fica escrito no `docker-compose.yml` nem no `.env`. Sem elas no terminal, as variáveis nem existem no container.
- O perfil `ecosort-pipeline` do AWS CLI assume a role usando o login da administradora (`source_profile = ecosort`). A role só lista os três buckets e lê, grava e apaga arquivos neles. Ela não consegue nem listar os outros buckets da conta, nem criar um bucket, nem tocar no IAM.
- Se aparecer uma chave sem token de sessão (o formato das chaves permanentes de usuário IAM), o pipeline avisa: `ATENÇÃO: ... parece uma chave permanente`.
- **Por que não montar o `~/.aws` no container:** o boto3 do pipeline (1.34) é anterior ao `aws login` e não entende as credenciais dele. Atualizar o boto3 só por isso arriscaria conflitos com o resto das dependências. E montar a pasta inteira de credenciais da administradora num container contraria a ideia de permissão mínima. As variáveis de ambiente temporárias resolvem as duas coisas. Num servidor de verdade (EC2, ECS), o equivalente é a role da própria máquina, sem nenhuma etapa manual.

**Decisões**
- **Na AWS, o pipeline não cria buckets.** Localmente, o `ensure_buckets` cria o que faltar. No S3, ele só confere e, se faltar algo, falha com uma mensagem que aponta para o `terraform apply`. Quem é dono da infraestrutura é o Terraform; a role nem tem a permissão. Um teste garante que, no modo S3, nenhuma chamada de criação acontece (o `Stubber` do botocore falha em qualquer chamada não prevista).
- **Nomes `MINIO_*` → `STORAGE_*`**, como prometido desde a etapa 0. Os nomes antigos continuam aceitos como reserva, para um `.env` antigo não quebrar; um teste cobre isso.
- **O que vai para o S3:** o mesmo que já ia para o SeaweedFS: metadados do batch e eventos do streaming (Bronze), as imagens se `ECOSORT_UPLOAD_IMAGES=true`, a Silver (Delta e Parquet) e a Gold exportada. As previsões do modelo (`bronze/predictions`) e o arquivo do DuckDB ficam só no disco local: as previsões são recriáveis a partir do modelo versionado, e o DuckDB é a cópia de consulta da Gold.
- **Custo:** cada execução faz algumas centenas de gravações no S3 (frações de centavo de dólar, cobertas pelos créditos). Com o upload das imagens ligado, a primeira execução grava 12 mil arquivos (alguns centavos).

**Permissão mínima, comprovada na conta real** (com as credenciais da role `ecosort-pipeline`):

| Teste | Resposta da AWS |
|---|---|
| listar os buckets da conta (`aws s3 ls`) | `AccessDenied`: *no identity-based policy allows the s3:ListAllMyBuckets action* |
| criar um bucket (`aws s3 mb`) | `AccessDenied`: *no identity-based policy allows the s3:CreateBucket action* |
| ler o bucket gold | funciona |

**Resultado no S3** (primeira execução real, `PASS=49` no dbt):

| Bucket | Arquivos | Tamanho |
|---|---|---|
| bronze | 2 | 1,6 MB (metadados do batch e o lote do streaming) |
| silver | 88 | 5,5 MB (Delta e Parquet) |
| gold | 8 | 67 KB (as 8 tabelas da Gold) |

- **Trocar o destino não migra o histórico:** a Bronze no S3 começa vazia e recebe só o que é escrito a partir da troca; as execuções antigas ficam no SeaweedFS. A Silver e a Gold ficam completas porque são reescritas a cada execução.
- **A Silver ficou lenta no S3:** a promoção levou 2 minutos (contra cerca de 15 segundos no local), porque são 88 arquivos pequenos atravessando a internet um a um. Na escala do projeto isso não importa; num volume real, o caminho seria o Spark gravar direto no S3 (conector `s3a`), em vez de gravar no disco e copiar.

**Bug encontrado na primeira execução:** o `.env.aws` foi copiado sem trocar `<conta>` pelo número da conta. O pipeline parou antes de gravar qualquer coisa (bom), mas com um erro de validação do botocore cheio de expressões regulares, e tentou 4 vezes (ruim: um `.env` errado não se resolve tentando de novo). Agora os nomes dos buckets são validados quando a configuração é lida, com uma mensagem que diz o que fazer, e essa validação roda no início do fluxo, fora das tarefas com novas tentativas. Um teste reproduz o caso.

**Bug no teste da correção, pego pelo CI:** o teste novo dos nomes válidos chamava `get_settings()`, que também cria as pastas de dados, e eu tinha esquecido de apontar uma delas para a pasta temporária. No CI, criar `/data` deu `PermissionError`. Na minha máquina de testes passou porque eu rodava como administrador, e no Windows passou criando uma pasta `C:\data` vazia de verdade. Agora o teste chama só a validação, sem efeito colateral. Para reproduzir o CI fielmente, a suíte passou a ser conferida também com um usuário sem privilégios.

**Como usar** (com `aws login --profile ecosort` feito e o `.env.aws` preenchido):
```powershell
aws configure export-credentials --profile ecosort-pipeline --format powershell | Out-String | Invoke-Expression
docker compose up --build
```
Para voltar ao modo local: renomeie o `.env.aws` (por exemplo, para `.env.aws.off`) e feche o terminal, o que apaga as credenciais da memória. O `.gitignore` ignora `.env.aws*` (com exceção do `.env.aws.example`): na primeira versão ele ignorava só o nome exato `.env.aws`, e o arquivo renomeado apareceu no `git status`. Foi pego na conferência antes do commit.

### Etapa 10 — Fechamento

**O que mudou:** o topo deste README virou uma vitrine (resumo, arquitetura, números e principais aprendizados) e as seções de cada etapa viraram este diário.

**Custos**

| Onde | Quanto | Por quê |
|---|---|---|
| Treino do modelo | US$ 0 | GPU gratuita dos Kaggle Notebooks |
| Pipeline (Docker) | US$ 0 | roda inteiro no computador |
| CI (GitHub Actions) | US$ 0 | gratuito para repositório público |
| Modelo publicado | US$ 0 | GitHub Release |
| AWS | US$ 0 cobrado | plano Free: o uso (uns 7 MB no S3 e algumas centenas de requisições) sai dos créditos de US$ 100 |

**A infraestrutura na AWS fica de pé até a conta fechar** (o plano Free termina em junho de 2027). O custo é desprezível e coberto pelos créditos, e o modo S3 pode ser rodado de novo para demonstração. Quando o plano terminar, a própria AWS fecha a conta. Para desfazer antes, é preciso esvaziar os buckets (inclusive as versões antigas, por causa do versionamento) e rodar `terraform destroy` em `infra/terraform/`.

**O que eu faria em seguida**
- **Banco do Prefect num volume do Docker:** hoje ele é um SQLite numa pasta do Windows montada no container, combinação que gerou `database is locked` e `disk I/O error` em algumas execuções (sem afetar os dados).
- **DuckDB sem trocar o arquivo:** o dbt recria o `ecosort.duckdb` a cada execução, e quem estiver conectado (DBeaver, Metabase) fica preso ao arquivo antigo até reconectar.
- **Spark gravando direto no S3** (conector `s3a`), em vez de gravar no disco e copiar: a promoção da Silver no S3 levou 2 minutos por causa dos 88 arquivos copiados um a um.
- **Revisão em tempo real no streaming e volta da resposta humana:** um tópico `residuos-revisao` para o operador da esteira e a resposta de quem revisou virando rótulo para o próximo treino. Hoje a regra de revisão existe num lugar só (o dbt); levá-la ao streaming exigiria a mesma regra em Python, com um teste garantindo que as duas concordam.
- **Calibrar a confiança do modelo** (*temperature scaling*): o modelo é subconfiante (confiança média de 0,91 para 95,9% de acerto). Calibrado, o limiar de 0,80 passaria a significar o que parece.
- **Versionar o dashboard do Metabase:** a configuração dele vive dentro do container e já se perdeu uma vez.
- **Atualizar o Prefect:** a versão 2 emite avisos de funções obsoletas do Pydantic a cada execução.
- **Estado remoto do Terraform** (S3 com trava), se o projeto passasse a ter mais de uma pessoa.

---

## Projeto original — EcoSort Lakehouse Docker Ready

> Documentação do projeto original, preservada como registro histórico. Algumas partes estão desatualizadas (MinIO, Kafka + Zookeeper); onde divergir, vale a seção [Como executar](#como-executar-revamp).

Implementação funcional do protótipo EcoSort, seguindo os documentos do repositório `leonardoamaral90/uniceub_ecosort_eng216` e usando a base Kaggle `sumn2u/garbage-classification-v2`.

A proposta implementada é um pipeline local em Docker Compose com:

- **Python** para ingestão batch do dataset Kaggle.
- **Apache Kafka + Zookeeper** (Confluent Platform 7.6.0) para simulação de streaming de câmeras.
- **MinIO** como object storage local compatível com S3.
- **PySpark + Delta Lake** para processamento Bronze → Silver.
- **Great Expectations** para validação de qualidade.
- **dbt + DuckDB** para transformação analítica Silver → Gold.
- **Prefect** para orquestração do pipeline.
- **Metabase v0.50.36 + DuckDB driver** para consumo BI.

> O dataset do Kaggle não é incluído no repositório. O projeto baixa automaticamente a base se você colocar suas credenciais Kaggle em `kaggle/kaggle.json` ou informar `KAGGLE_USERNAME` e `KAGGLE_KEY` no `.env`.

---

### 1. Pré-requisitos

Instale:

- Docker Desktop (versão 24+)
- Docker Compose v2
- Conta Kaggle com API Token

No Kaggle, gere o token em:

`Account → Settings → API → Create New Token`

Será baixado um arquivo chamado `kaggle.json`.

---

### 2. Como executar

#### Passo 1 — configurar ambiente

Copie o arquivo de exemplo:

```bash
cp .env.example .env
```

No Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

#### Passo 2 — colocar credencial Kaggle

Crie a pasta `kaggle` e coloque o arquivo `kaggle.json` dentro dela:

```text
uniceub_ecosort_eng216/
└── kaggle/
    └── kaggle.json
```

Também é possível usar variáveis no `.env`:

```env
KAGGLE_USERNAME=seu_usuario
KAGGLE_KEY=sua_chave
```

#### Passo 3 — subir tudo

```bash
docker compose up --build
```

Esse comando inicia toda a stack e executa automaticamente o fluxo principal do Prefect uma vez.

> Na primeira execução o build pode demorar 5–10 minutos, pois baixa as imagens do Kafka, MinIO, Metabase e compila o Java (Temurin 17).

---

### 3. URLs locais

| Serviço | URL | Usuário/Senha padrão |
|---|---|---|
| MinIO Console | http://localhost:9001 | `ecosort` / `ecosort123` |
| Prefect UI | http://localhost:4200 | não exige login local |
| Great Expectations Data Docs | http://localhost:8088 | não exige login |
| Metabase | http://localhost:3000 | configurar no primeiro acesso |

---

### 4. Configurando o dashboard no Metabase

O Metabase requer configuração manual no primeiro acesso:

#### 4.1 — Criar conta

Acesse http://localhost:3000 e clique em **Let's get started**. Preencha nome, e-mail e senha (podem ser fictícios para uso local).

#### 4.2 — Conectar o DuckDB

Na etapa **Add your data**, selecione **DuckDB** e preencha:

| Campo | Valor |
|---|---|
| Display name | `EcoSort` |
| Database file | `/data/duckdb/ecosort.duckdb` |

Clique em **Connect database**.

> Se o driver DuckDB não aparecer na lista, aguarde o container finalizar o download do plugin (pode levar 1–2 minutos) e recarregue a página.

#### 4.3 — Dashboard de Gestão de Resíduos

Após conectar o banco, acesse **Our analytics** e abra o dashboard **EcoSort — Gestão de Resíduos**, que exibe:

- **Taxa de Reciclabilidade** — percentual geral de itens recicláveis
- **Total de Itens Processados** — volume total classificado
- **Total de Recicláveis** — contagem de itens recicláveis
- **Volume por Turno** — distribuição de resíduos por turno (Manhã, Tarde, Noite)
- **Resíduos por Classe** — quantidade por categoria de resíduo
- **Série Temporal** — evolução dos eventos ao longo do tempo

---

### 5. Ordem correta de execução da arquitetura

A orquestração principal fica em `src/ecosort/orchestration/flows.py` e executa:

1. **Preparação MinIO** — cria buckets `bronze`, `silver` e `gold`.
2. **Dataset Kaggle** — verifica se o dataset já está em `data/raw/garbage-classification-v2`; se não estiver, baixa pelo Kaggle API.
3. **Ingestão Batch Python → Bronze** — lê as subpastas por classe, gera metadados e grava Parquet na Bronze.
4. **Simulação Streaming Kafka** — publica eventos JSON no tópico `residuos-eventos` e consome para a Bronze.
5. **PySpark Bronze → Silver Candidate** — normaliza, deduplica e aplica a regra reciclável/não reciclável.
6. **Great Expectations** — valida colunas obrigatórias, classes esperadas, booleanos e faixa de confiança.
7. **Promoção para Silver** — escreve a Silver em Delta Lake e exporta Parquet para dbt/DuckDB.
8. **dbt Silver → Gold** — cria modelos analíticos: totais por classe, taxa de reciclabilidade, volume por turno e série temporal.
9. **DuckDB para Metabase** — consolida as tabelas Gold em `data/duckdb/ecosort.duckdb`.
10. **Upload Gold para MinIO** — publica os Parquets Gold no bucket `gold`.

---

### 6. Estrutura principal

```text
.
├── docker-compose.yml
├── Dockerfile
├── .env.example
├── requirements.txt
├── dbt/
│   ├── dbt_project.yml
│   ├── profiles.yml
│   └── models/gold/
├── docs/
│   ├── arquitetura-funcional.md
│   └── ordem-execucao.md
├── metabase/
│   └── Dockerfile
├── scripts/
│   ├── run_pipeline.sh
│   └── wait_for_tcp.py
└── src/ecosort/
    ├── config.py
    ├── class_map.py
    ├── storage.py
    ├── dataset.py
    ├── ingestion/
    ├── processing/
    ├── quality/
    ├── transformation/
    ├── dashboard/
    └── orchestration/
```

---

### 7. Modo amostra

Por padrão, `ECOSORT_ALLOW_SAMPLE_DATA=true` no `.env.example`. Isso permite que a stack suba mesmo sem credenciais Kaggle, gerando uma pequena amostra sintética para validar Docker, MinIO, Prefect, Spark, GE, dbt, DuckDB e Metabase.

Para executar obrigatoriamente com a base real do Kaggle, altere:

```env
ECOSORT_ALLOW_SAMPLE_DATA=false
```

---

### 8. Comandos úteis

Executar apenas o pipeline novamente:

```bash
docker compose run --rm pipeline
```

Executar producer contínuo de Kafka:

```bash
docker compose --profile streaming up kafka-producer
```

Executar consumer contínuo de Kafka:

```bash
docker compose --profile streaming up kafka-consumer
```

Parar e remover containers:

```bash
docker compose down
```

Limpar volumes e dados gerados:

```bash
docker compose down -v
rm -rf data
```

No Windows PowerShell:

```powershell
docker compose down -v
Remove-Item -Recurse -Force data
```

---

### 9. Observações importantes

- O Spark roda em modo `local[*]`, como previsto nos documentos do projeto.
- A camada Silver é gravada em Delta Lake e exportada também como Parquet para viabilizar dbt/DuckDB local.
- O Metabase utiliza a versão **v0.50.36** com o driver comunitário DuckDB 1.0.0, instalado no build do container.
- O Kafka e Zookeeper utilizam as imagens **Confluent Platform 7.6.0** (`confluentinc/cp-kafka` e `confluentinc/cp-zookeeper`).
- O Java utilizado no container do pipeline é o **Temurin 17** (Adoptium), necessário para compatibilidade com PySpark 3.5 e Delta Lake 3.2.
- O repositório não contém imagens do Kaggle, credenciais ou dados sensíveis.
