package org.example.hajarsamouh;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.DocumentSplitter;
import dev.langchain4j.data.document.loader.ClassPathDocumentLoader;
import dev.langchain4j.data.document.parser.apache.tika.ApacheTikaDocumentParser;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.memory.ChatMemory;
import dev.langchain4j.memory.chat.MessageWindowChatMemory;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.bgesmallenv15q.BgeSmallEnV15QuantizedEmbeddingModel;
import dev.langchain4j.model.googleai.GoogleAiGeminiChatModel;
import dev.langchain4j.rag.DefaultRetrievalAugmentor;
import dev.langchain4j.rag.RetrievalAugmentor;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.EmbeddingStoreContentRetriever;
import dev.langchain4j.rag.query.router.LanguageModelQueryRouter;
import dev.langchain4j.rag.query.router.QueryRouter;
import dev.langchain4j.service.AiServices;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;

import java.time.Duration;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Scanner;
import java.util.logging.ConsoleHandler;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * Test 3 : routage entre 2 sources de documents.
 * Un LanguageModelQueryRouter demande au LLM de choisir le (ou les) ContentRetriever à utiliser.
 */
public class TestRoutage {

    // Les 2 fichiers (dans src/main/resources)
    private static final String FICHIER_IA = "rag.pdf";
    private static final String FICHIER_AUTRE = "30-recettes-preferees-des-francais.pdf";

    public static void main(String[] args) {
        configureLogger();

        // Le modèle de langage (Gemini), utilisé pour répondre aux questions et pour le routage
        ChatModel model = GoogleAiGeminiChatModel.builder()
                .apiKey(System.getenv("GEMINI_KEY"))
                .modelName("gemini-3.5-flash")
                .timeout(Duration.ofSeconds(180))
                .maxRetries(3)
                .logRequestsAndResponses(true)
                .build();

        EmbeddingModel embeddingModel = new BgeSmallEnV15QuantizedEmbeddingModel();

        // ===== Phase 1 : ingestion des 2 documents dans 2 EmbeddingStores différents =====
        EmbeddingStore<TextSegment> storeIA = creerEmbeddingStore(FICHIER_IA, embeddingModel);
        EmbeddingStore<TextSegment> storeAutre = creerEmbeddingStore(FICHIER_AUTRE, embeddingModel);

        // ===== Phase 2 : récupération =====
        // Un ContentRetriever pour chaque fichier
        ContentRetriever retrieverIA = creerContentRetriever(storeIA, embeddingModel);
        ContentRetriever retrieverAutre = creerContentRetriever(storeAutre, embeddingModel);

        // Descriptions du contenu des sources, en langage naturel (lues par le LLM)
        Map<ContentRetriever, String> descriptions = new HashMap<>();
        descriptions.put(retrieverIA,
                "Support de cours sur le fine-tuning et le RAG (Retrieval Augmented Generation) "
                        + "avec les modèles de langage (LLM) : intelligence artificielle, embeddings, LangChain4j");
        descriptions.put(retrieverAutre,
                "Livre de cuisine : les 30 recettes préférées des Français "
                        + "(ingrédients, préparation, temps de cuisson, plats)");

        // Le QueryRouter qui laisse le LLM choisir la bonne source
        QueryRouter queryRouter = new LanguageModelQueryRouter(model, descriptions);

        RetrievalAugmentor retrievalAugmentor = DefaultRetrievalAugmentor.builder()
                .queryRouter(queryRouter)
                .build();

        ChatMemory chatMemory = MessageWindowChatMemory.withMaxMessages(10);

        Assistant assistant = AiServices.builder(Assistant.class)
                .chatModel(model)
                .chatMemory(chatMemory)
                .retrievalAugmentor(retrievalAugmentor)
                .build();

        conversationAvec(assistant);
    }

    /**
     * Phase 1 du RAG pour un fichier : charge le document, le découpe en segments, calcule les embeddings
     * et les enregistre dans un nouveau magasin d'embeddings en mémoire.
     *
     * @param nomFichier     nom du fichier PDF dans le classpath (src/main/resources).
     * @param embeddingModel le modèle d'embedding.
     * @return le magasin d'embeddings qui contient les segments du fichier.
     */
    private static EmbeddingStore<TextSegment> creerEmbeddingStore(String nomFichier,
                                                                   EmbeddingModel embeddingModel) {
        Document document = ClassPathDocumentLoader.loadDocument(nomFichier, new ApacheTikaDocumentParser());
        DocumentSplitter splitter = DocumentSplitters.recursive(300, 30);
        List<TextSegment> segments = splitter.split(document);
        List<Embedding> embeddings = embeddingModel.embedAll(segments).content();
        EmbeddingStore<TextSegment> embeddingStore = new InMemoryEmbeddingStore<>();
        embeddingStore.addAll(embeddings, segments);
        return embeddingStore;
    }

    /**
     * Phase 2 du RAG : crée un ContentRetriever pour un magasin d'embeddings
     * (les 2 résultats les plus pertinents, de score au moins 0,5).
     */
    private static ContentRetriever creerContentRetriever(EmbeddingStore<TextSegment> embeddingStore,
                                                          EmbeddingModel embeddingModel) {
        return EmbeddingStoreContentRetriever.builder()
                .embeddingStore(embeddingStore)
                .embeddingModel(embeddingModel)
                .maxResults(2)
                .minScore(0.5)
                .build();
    }

    /**
     * Permet de poser plusieurs questions à l'assistant sans recompiler.
     * Taper "fin" pour arrêter la conversation.
     */
    private static void conversationAvec(Assistant assistant) {
        try (Scanner scanner = new Scanner(System.in)) {
            while (true) {
                System.out.println("==================================================");
                System.out.println("Posez votre question : ");
                String question = scanner.nextLine();
                if (question.isBlank()) {
                    continue;
                }
                System.out.println("==================================================");
                if ("fin".equalsIgnoreCase(question)) {
                    break;
                }
                try {
                    String reponse = assistant.chat(question);
                    System.out.println("Assistant : " + reponse);
                } catch (Exception e) {
                    System.out.println("Erreur : " + e.getMessage());
                }
                System.out.println("==================================================");
            }
        }
    }

    private static void configureLogger() {
        Logger packageLogger = Logger.getLogger("dev.langchain4j");
        packageLogger.setLevel(Level.FINE);
        packageLogger.setUseParentHandlers(false);
        ConsoleHandler handler = new ConsoleHandler();
        handler.setLevel(Level.FINE);
        packageLogger.addHandler(handler);
    }
}