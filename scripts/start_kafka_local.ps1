# Start the workspace-local Kafka release on Windows when a Docker engine is unavailable.
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$downloads = Join-Path $projectRoot '.runtime/kafka-downloads'
$java = Join-Path $downloads 'jdk-21.0.13.1+2-jre/bin/java.exe'
$distribution = Join-Path $downloads 'kafka_2.13-4.1.2'
$libraries = Join-Path $distribution 'libs/*'

if (!(Test-Path -LiteralPath $java -PathType Leaf) -or !(Test-Path -LiteralPath (Join-Path $distribution 'libs') -PathType Container)) {
    throw "Extract the pinned Kafka and Temurin archives into $downloads before starting Kafka."
}

$state = Join-Path $projectRoot '.runtime/kafka-local'
$data = Join-Path $state 'data'
$temporary = Join-Path $state 'tmp'
$properties = Join-Path $state 'server.properties'
New-Item -ItemType Directory -Force -Path $data, $temporary | Out-Null

$dataInProperties = $data.Replace('\', '/')
@"
process.roles=broker,controller
node.id=1
controller.quorum.voters=1@127.0.0.1:9093
controller.listener.names=CONTROLLER
listeners=PLAINTEXT://127.0.0.1:9092,CONTROLLER://127.0.0.1:9093
advertised.listeners=PLAINTEXT://127.0.0.1:9092
listener.security.protocol.map=CONTROLLER:PLAINTEXT,PLAINTEXT:PLAINTEXT
inter.broker.listener.name=PLAINTEXT
log.dirs=$dataInProperties
auto.create.topics.enable=false
num.partitions=1
offsets.topic.replication.factor=1
transaction.state.log.replication.factor=1
transaction.state.log.min.isr=1
group.initial.rebalance.delay.ms=0
"@ | Set-Content -LiteralPath $properties -Encoding ASCII

$logging = Join-Path $distribution 'config/log4j2.yaml'
$javaArguments = @('-Xms128m', '-Xmx768m', "-Djava.io.tmpdir=$temporary", "-Dkafka.logs.dir=$state", "-Dlog4j2.configurationFile=$logging", '-cp', $libraries)

if (!(Test-Path -LiteralPath (Join-Path $data 'meta.properties') -PathType Leaf)) {
    & $java @javaArguments kafka.tools.StorageTool format --cluster-id MkU3OEVBNTcwNTJENDM2Qk --config $properties
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

& $java @javaArguments kafka.Kafka $properties
exit $LASTEXITCODE
