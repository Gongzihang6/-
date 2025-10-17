# GitHub Actions: 自动化LLM应用的CI/CD流程

GitHub Actions是一个深度集成在GitHub平台中的持续集成与持续交付（CI/CD）服务。它允许开发者在代码仓库中直接定义、执行、管理和自动化软件开发的全过程，从构建、测试到部署。对于LLM应用开发，GitHub Actions是实现MLOps自动化的核心工具。

## 1. GitHub Actions核心概念

-   **Workflow (工作流)**: 由一个或多个Job组成，通过一个YAML文件定义，存放在代码仓库的`.github/workflows`目录下。
-   **Event (事件)**: 触发工作流运行的特定活动，例如`push`代码到分支、创建`pull_request`、或按`schedule`设定的时间。
-   **Job (任务)**: 工作流中的一个执行单元，由一系列`steps`组成，运行在指定的`runner`上。默认情况下，多个Job会并行执行。
-   **Step (步骤)**: Job中的一个独立操作，可以是一条shell命令，也可以是使用一个预先构建好的`action`。
-   **Action (动作)**: 一个可复用的代码单元，用于执行常见的自动化任务。GitHub Marketplace上有数以万计的官方及社区贡献的Action，极大地简化了工作流的编写。
-   **Runner (执行器)**: 运行工作流的服务器。GitHub提供托管的Runner（`ubuntu-latest`, `windows-latest`等），但它们不带GPU。对于LLM应用，最关键的是可以配置**自托管Runner (Self-hosted Runner)**，让你在自己的GPU服务器上执行任务。

## 2. 为何GitHub Actions是LLM应用的理想选择？

-   **无缝集成**: 与代码托管在同一平台，提供了从开发到部署的统一、流畅体验。
-   **强大的生态系统**: Marketplace中有海量的Action，可以轻松实现与云服务商（AWS/GCP/Azure）、Docker Hub、Kubernetes等的集成。
-   **通过自托管Runner实现GPU支持**: 这是最关键的一点。你可以将任何具有GPU的物理机或云主机注册为自托管Runner。这使得在CI/CD流程中执行**模型评估、量化、甚至短时间的微调**等GPU密集型任务成为可能。
-   **矩阵构建 (Matrix Builds)**: 可以轻松地配置工作流，使其在多个Python版本、CUDA版本或操作系统上并行运行，确保应用的兼容性。
-   **安全的密钥管理**: 提供加密的Secrets存储，用于安全地管理API密钥、云服务凭证、Docker Hub密码等敏感信息。

## 3. 工作流示例1: CI流水线 (构建并推送Docker镜像)

这个工作流会在每次有代码推送到`main`分支时，自动构建应用的Docker镜像并将其推送到Docker Hub。

**路径**: `.github/workflows/main-ci.yml`

```yaml
name: Build and Push LLM App Docker Image

on:
  push:
    branches: [ "main" ]

jobs:
  build-and-push:
    runs-on: ubuntu-latest # 使用GitHub托管的CPU Runner
    steps:
      - name: Checkout code
        uses: actions/checkout@v3

      - name: Set up Docker Buildx
        uses: docker/setup-buildx-action@v2

      - name: Login to Docker Hub
        uses: docker/login-action@v2
        with:
          username: ${{ secrets.DOCKERHUB_USERNAME }}
          password: ${{ secrets.DOCKERHUB_TOKEN }}

      - name: Build and push image
        uses: docker/build-push-action@v4
        with:
          context: . # Dockerfile的路径
          push: true
          tags: |
            your-dockerhub-username/your-llm-app:latest
            your-dockerhub-username/your-llm-app:${{ github.sha }}
```

## 4. 工作流示例2: 在GPU上进行模型评估

这个工作流会在每次创建指向`main`分支的Pull Request时，在一个自托管的GPU Runner上运行模型评估脚本，并将结果作为评论发布到PR中，以防止模型性能衰退。

**路径**: `.github/workflows/gpu-evaluation.yml`

```yaml
name: GPU Model Evaluation

on:
  pull_request:
    branches: [ "main" ]

jobs:
  evaluate-on-gpu:
    # 关键：指定使用自托管的Runner
    runs-on: self-hosted

    steps:
      - name: Checkout code
        uses: actions/checkout@v3

      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: '3.10'

      - name: Install dependencies
        run: |
          pip install torch --index-url https://download.pytorch.org/whl/cu118
          pip install -r requirements-eval.txt

      - name: Run evaluation script
        id: evaluation
        run: |
          # 运行评估脚本，并将结果输出到一个变量中
          EVAL_RESULT=$(python scripts/evaluate_model.py)
          echo "result=$EVAL_RESULT" >> $GITHUB_OUTPUT

      - name: Post evaluation result to PR
        uses: actions/github-script@v6
        with:
          script: |
            github.rest.issues.createComment({
              issue_number: context.issue.number,
              owner: context.repo.owner,
              repo: context.repo.repo,
              body: '## Model Evaluation Result 📊\n\n${{ steps.evaluation.outputs.result }}'
            })
```

## 5. 最佳实践

-   **隔离GPU工作负载**: 仅在绝对需要GPU的Job中指定`runs-on: self-hosted`。对于Linting、单元测试等CPU任务，使用成本更低的GitHub托管Runner。
-   **善用缓存**: 使用`actions/cache`来缓存Python包、Docker层、甚至是下载的数据集和模型。这可以极大地缩短工作流的执行时间，节省计算资源。
-   **使用OIDC进行云端认证**: 相比于将长期有效的云密钥存储在Secrets中，更安全的方式是使用OpenID Connect (OIDC)。这允许你的工作流动态地从云服务商（如AWS, GCP）获取短期的访问令牌，无需存储任何静态密钥。
-   **监控自托管Runner的成本**: 自托管的GPU Runner会产生云服务费用。考虑为其配置自动伸缩（scale-to-zero），确保只在有任务执行时才启动实例，从而控制成本。