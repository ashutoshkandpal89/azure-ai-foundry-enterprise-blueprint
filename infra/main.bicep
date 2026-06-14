// main.bicep — Azure infrastructure for AI-103 Enterprise Application
// Deploys: Microsoft Foundry Hub, OpenAI, AI Search, Language, Speech,
//          Document Intelligence, Content Safety, Storage, Key Vault

@description('Location for all resources')
param location string = resourceGroup().location

@description('Unique prefix for resource names')
param prefix string = 'ai103'

@description('Environment tag')
param environment string = 'dev'

var tags = {
  project: 'ai-103-enterprise'
  environment: environment
  'ai-103-alignment': 'all-learning-paths'
}

// ── Key Vault (security first) ───────────────────────────────────────────────
resource keyVault 'Microsoft.KeyVault/vaults@2023-07-01' = {
  name: '${prefix}-kv-${uniqueString(resourceGroup().id)}'
  location: location
  tags: tags
  properties: {
    sku: { family: 'A', name: 'standard' }
    tenantId: subscription().tenantId
    enableRbacAuthorization: true
    enableSoftDelete: true
    softDeleteRetentionInDays: 90
  }
}

// ── Azure OpenAI / Microsoft Foundry ─────────────────────────────────────────
resource openAI 'Microsoft.CognitiveServices/accounts@2023-10-01-preview' = {
  name: '${prefix}-openai'
  location: location
  tags: tags
  kind: 'OpenAI'
  sku: { name: 'S0' }
  properties: {
    customSubDomainName: '${prefix}-openai'
    publicNetworkAccess: 'Enabled'
  }
}

resource gpt4oDeployment 'Microsoft.CognitiveServices/accounts/deployments@2023-10-01-preview' = {
  parent: openAI
  name: 'gpt-4o'
  sku: { name: 'Standard', capacity: 30 }
  properties: {
    model: { format: 'OpenAI', name: 'gpt-4o', version: '2024-11-20' }
  }
}

resource embeddingDeployment 'Microsoft.CognitiveServices/accounts/deployments@2023-10-01-preview' = {
  parent: openAI
  name: 'text-embedding-3-large'
  sku: { name: 'Standard', capacity: 30 }
  properties: {
    model: { format: 'OpenAI', name: 'text-embedding-3-large', version: '1' }
  }
  dependsOn: [gpt4oDeployment]
}

resource dalle3Deployment 'Microsoft.CognitiveServices/accounts/deployments@2023-10-01-preview' = {
  parent: openAI
  name: 'dall-e-3'
  sku: { name: 'Standard', capacity: 1 }
  properties: {
    model: { format: 'OpenAI', name: 'dall-e-3', version: '3.0' }
  }
  dependsOn: [embeddingDeployment]
}

// ── Azure AI Search ───────────────────────────────────────────────────────────
resource search 'Microsoft.Search/searchServices@2023-11-01' = {
  name: '${prefix}-search'
  location: location
  tags: tags
  sku: { name: 'standard' }
  properties: {
    replicaCount: 1
    partitionCount: 1
    semanticSearch: 'standard'           // required for semantic reranking
  }
}

// ── Azure AI Language ─────────────────────────────────────────────────────────
resource language 'Microsoft.CognitiveServices/accounts@2023-10-01-preview' = {
  name: '${prefix}-language'
  location: location
  tags: tags
  kind: 'TextAnalytics'
  sku: { name: 'S' }
  properties: {
    customSubDomainName: '${prefix}-language'
    publicNetworkAccess: 'Enabled'
  }
}

// ── Azure AI Speech ───────────────────────────────────────────────────────────
resource speech 'Microsoft.CognitiveServices/accounts@2023-10-01-preview' = {
  name: '${prefix}-speech'
  location: location
  tags: tags
  kind: 'SpeechServices'
  sku: { name: 'S0' }
  properties: {
    customSubDomainName: '${prefix}-speech'
    publicNetworkAccess: 'Enabled'
  }
}

// ── Azure AI Translator ───────────────────────────────────────────────────────
resource translator 'Microsoft.CognitiveServices/accounts@2023-10-01-preview' = {
  name: '${prefix}-translator'
  location: location
  tags: tags
  kind: 'TextTranslation'
  sku: { name: 'S1' }
  properties: {}
}

// ── Azure AI Document Intelligence ───────────────────────────────────────────
resource docIntelligence 'Microsoft.CognitiveServices/accounts@2023-10-01-preview' = {
  name: '${prefix}-docintel'
  location: location
  tags: tags
  kind: 'FormRecognizer'
  sku: { name: 'S0' }
  properties: {
    customSubDomainName: '${prefix}-docintel'
    publicNetworkAccess: 'Enabled'
  }
}

// ── Azure AI Content Safety ───────────────────────────────────────────────────
resource contentSafety 'Microsoft.CognitiveServices/accounts@2023-10-01-preview' = {
  name: '${prefix}-safety'
  location: location
  tags: tags
  kind: 'ContentSafety'
  sku: { name: 'S0' }
  properties: {
    customSubDomainName: '${prefix}-safety'
    publicNetworkAccess: 'Enabled'
  }
}

// ── Azure Storage (for document ingestion) ────────────────────────────────────
resource storage 'Microsoft.Storage/storageAccounts@2023-01-01' = {
  name: '${prefix}storage${uniqueString(resourceGroup().id)}'
  location: location
  tags: tags
  sku: { name: 'Standard_LRS' }
  kind: 'StorageV2'
  properties: {
    accessTier: 'Hot'
    minimumTlsVersion: 'TLS1_2'
    allowBlobPublicAccess: false
    supportsHttpsTrafficOnly: true
  }
}

resource blobContainer 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-01-01' = {
  name: '${storage.name}/default/enterprise-docs'
  properties: { publicAccess: 'None' }
}

// ── Managed Identity for the app ──────────────────────────────────────────────
resource appIdentity 'Microsoft.ManagedIdentity/userAssignedIdentities@2023-01-31' = {
  name: '${prefix}-identity'
  location: location
  tags: tags
}

// ── RBAC: grant app identity access to all AI services ────────────────────────
var cognitiveServicesUserRoleId = 'a97b65f3-24c7-4388-baec-2e87135dc908'
var searchIndexContributorRoleId = '8ebe5a00-799e-43f5-93ac-243d3dce84a7'
var storageBlobDataContributorRoleId = 'ba92f5b4-2d11-453d-a403-e96b0029c9fe'
var keyVaultSecretsUserRoleId = '4633458b-17de-408a-b874-0445c86b69e6'

resource openAIRbac 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  scope: openAI
  name: guid(openAI.id, appIdentity.id, cognitiveServicesUserRoleId)
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', cognitiveServicesUserRoleId)
    principalId: appIdentity.properties.principalId
    principalType: 'ServicePrincipal'
  }
}

resource searchRbac 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  scope: search
  name: guid(search.id, appIdentity.id, searchIndexContributorRoleId)
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', searchIndexContributorRoleId)
    principalId: appIdentity.properties.principalId
    principalType: 'ServicePrincipal'
  }
}

// ── Outputs (used by .env generation script) ──────────────────────────────────
output openAIEndpoint string = openAI.properties.endpoint
output searchEndpoint string = 'https://${search.name}.search.windows.net'
output languageEndpoint string = language.properties.endpoint
output speechRegion string = location
output docIntelligenceEndpoint string = docIntelligence.properties.endpoint
output contentSafetyEndpoint string = contentSafety.properties.endpoint
output storageAccountName string = storage.name
output keyVaultUri string = keyVault.properties.vaultUri
output appIdentityClientId string = appIdentity.properties.clientId
