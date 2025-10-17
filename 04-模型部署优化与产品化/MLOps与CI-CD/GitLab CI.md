# GitLab CI/CD: 一体化的LLM应用自动化平台

GitLab CI/CD是GitLab内置的一套强大的工具，用于实现软件开发生命周期的自动化。作为一个“一体化”的DevOps平台，GitLab将代码仓库、CI/CD、容器注册中心、软件包管理等功能无缝集成在一起，为LLM应用的开发和部署提供了端到端的解决方案。

## 1. GitLab CI/CD核心概念

-   **.gitlab-ci.yml**: 这是定义CI/CD流水线的核心文件，位于代码仓库的根目录。所有的`stages`和`jobs`都在此文件中声明。
-   **Pipeline (流水线)**: CI/CD的最高层级，代表了一次完整的构建、测试、部署流程。通常由`git push`或合并请求等事件触发。
-   **Stage (阶段)**: 用于定义流水线的逻辑步骤，如`build`, `test`, `deploy`。同一`stage`下的`jobs`可以并行执行，但`stages`之间是按顺序执行的，前一个`stage`的所有`jobs`成功后，下一个`stage`才会开始。
-   **Job (任务)**: 流水线中的原子操作，负责执行具体的命令。例如，一个`job`可以负责编译代码，另一个`job`负责运行测试。
-   **Runner (执行器)**: 执行`job`中定义命令的代理程序。GitLab提供了共享的Runner，但更重要的是，它允许你注册自己的**特定Runner (Specific Runner)**。这对于需要GPU等特殊硬件的LLM应用至关重要。

## 2. GitLab CI/CD vs. GitHub Actions

| 特性 | GitLab CI/CD | GitHub Actions |
| :--- | :--- | :--- |
| **集成哲学** | **一体化平台 (All-in-one)**: 内置容器注册中心、包管理、安全扫描等。 | **模块化、市场驱动**: 核心是代码仓库，其他功能常依赖Marketplace中的第三方Action或外部服务。 |
| **Runner管理** | 通过**标签(Tags)**对Runner进行分类和调度，控制非常精细。 | 通过`runs-on`指定Runner类型，自托管Runner的管理相对简单。 |
| **配置语法** | 使用`stages`关键字定义严格的阶段顺序，结构清晰。 | 使用`needs`关键字可以创建灵活的DAG（有向无环图）依赖关系。 |
| **生态系统** | 功能内置，开箱即用。 | 拥有更庞大、更活跃的社区驱动的Action Marketplace。 |

对于LLM应用，两者最大的共同点是都支持**自托管Runner**来解决GPU资源的问题。GitLab通过其强大的**标签系统**，在调度GPU任务方面提供了更精细的控制力。

## 3. LLM应用的`.gitlab-ci.yml`示例

以下是一个典型的多阶段流水线配置，用于构建LLM应用的Docker镜像，在GPU上进行评估，并最终部署。

```yaml
# .gitlab-ci.yml

stages:
  - build
  - test
  - deploy

variables:
  # 使用预定义变量，构建镜像标签
  IMAGE_TAG: $CI_REGISTRY_IMAGE:$CI_COMMIT_SHA

build_image:
  stage: build
  image: docker:20.10.16 # 使用官方的Docker镜像作为执行环境
  services:
    - docker:20.10.16-dind # 启动一个“Docker in Docker”服务，以便在Job内构建镜像
  script:
    # $CI_REGISTRY_USER, $CI_REGISTRY_PASSWORD, $CI_REGISTRY 都是GitLab预定义的变量
    - docker login -u $CI_REGISTRY_USER -p $CI_REGISTRY_PASSWORD $CI_REGISTRY
    - docker build -t $IMAGE_TAG -t $CI_REGISTRY_IMAGE:latest .
    - docker push $IMAGE_TAG
    - docker push $CI_REGISTRY_IMAGE:latest
  # 这个Job可以在任何标准的CPU Runner上运行

evaluate_model_on_gpu:
  stage: test
  image: python:3.10
  tags:
    - gpu # 关键：此Job只会被分配给带有“gpu”标签的Runner
  script:
    - pip install -r requirements.txt
    - echo "Running model evaluation on a GPU-enabled runner..."
    - python scripts/evaluate_model.py
  # 这个Job必须在一个配置了GPU并注册了“gpu”标签的自托管Runner上运行

deploy_to_production:
  stage: deploy
  script:
    - echo "Deploying $IMAGE_TAG to production..."
    # 此处应包含你的部署脚本，例如使用kubectl应用新的配置
    # - kubectl set image deployment/my-llm-app my-app-container=$IMAGE_TAG
  environment:
    name: production
    url: https://production.example.com
  when: manual # 生产部署设置为手动触发，增加一道安全门槛
  only:
    - main # 仅在main分支的流水线中显示此Job
```

## 4. 最佳实践

-   **充分利用内置组件**: 优先使用GitLab集成的Container Registry、Package Registry等功能。这简化了认证和管理，保持了DevOps流程的内聚性。
-   **精细化管理Runner**: 为你的自托管Runner打上详细的标签，如`gpu`, `cuda-12.1`, `high-memory`等。这使得你可以将特定的任务精确地调度到最合适的机器上。
-   **配置缓存(Cache)**: 使用`cache`关键字来缓存依赖项（如pip/npm包）、数据集等，以加速后续的流水线运行并节省资源。
-   **安全地管理密钥**: 在`Settings > CI/CD > Variables`中存储所有敏感信息（API密钥、密码、Token）。将变量标记为`Protected`使其只对受保护的分支可用，标记为`Masked`以防止其在Job日志中意外泄露。