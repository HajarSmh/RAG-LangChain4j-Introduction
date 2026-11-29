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
import dev.langchain4j.model.input.Prompt;
import dev.langchain4j.model.input.PromptTemplate;
import dev.langchain4j.rag.DefaultRetrievalAugmentor;
import dev.langchain4j.rag.RetrievalAugmentor;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.EmbeddingStoreContentRetriever;
import dev.langchain4j.rag.content.retriever.WebSearchContentRetriever;
import dev.langchain4j.rag.query.Query;
import dev.langchain4j.rag.query.router.DefaultQueryRouter;
import dev.langchain4j.rag.query.router.QueryRouter;
import dev.langchain4j.service.AiServices;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;
import dev.langchain4j.web.search.WebSearchEngine;
import dev.langchain4j.web.search.tavily.TavilyWebSearchEngine;

import java.time.Duration;
import java.util.Collection;
import java.util.List;
import java.util.Map;
import java.util.Scanner;
import java.util.logging.ConsoleHandler;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * Test 5 : RAG avec le support de cours (PDF) et une recherche sur le Web (Tavily).
 */
public class Test4 {

    public static void main(String[] args) {
        configureLogger();

        // Le modèle de langage (Gemini)
        ChatModel model = GoogleAiGeminiChatModel.builder()
                .apiKey(System.getenv("GEMINI_KEY"))
                .modelName("gemini-3.5-flash")
                .timeout(Duration.ofSeconds(180))
                .maxRetries(3)
                .logRequestsAndResponses(true)
                .build();

        // ===== Phase 1 : ingestion du PDF (comme dans le RAG naïf) =====
        Document document = ClassPathDocumentLoader.loadDocument("rag.pdf", new ApacheTikaDocumentParser());
        DocumentSplitter splitter = DocumentSplitters.recursive(300, 30);
        List<TextSegment> segments = splitter.split(document);

        EmbeddingModel embeddingModel = new BgeSmallEnV15QuantizedEmbeddingModel();
        List<Embedding> embeddings = embeddingModel.embedAll(segments).content();

        EmbeddingStore<TextSegment> embeddingStore = new InMemoryEmbeddingStore<>();
        embeddingStore.addAll(embeddings, segments);

        // ===== Phase 2 =====
        // ContentRetriever pour le PDF
        ContentRetriever contentRetrieverPdf = EmbeddingStoreContentRetriever.builder()
                .embeddingStore(embeddingStore)
                .embeddingModel(embeddingModel)
                .maxResults(2)
                .minScore(0.5)
                .build();

        // Moteur de recherche sur le Web (Tavily) ; la clé est dans une variable d'environnement
        WebSearchEngine webSearchEngine = TavilyWebSearchEngine.builder()
                .apiKey(System.getenv("TAVILY_KEY"))
                .build();

        // ContentRetriever qui utilise le moteur de recherche
        ContentRetriever contentRetrieverWeb = WebSearchContentRetriever.builder()
                .webSearchEngine(webSearchEngine)
                .build();

        // ---------------------------------------------------------------------------------------------
        // CODE INITIAL (mis en commentaire pour qu'il puisse être lu par le correcteur) :
        // le DefaultQueryRouter envoie TOUJOURS la question aux 2 ContentRetrievers.
        //
        //QueryRouter queryRouter = new DefaultQueryRouter(contentRetrieverPdf, contentRetrieverWeb);
        // ---------------------------------------------------------------------------------------------

        // CODE CORRIGÉ : le LLM décide si le PDF doit être utilisé.
        // Si la question ne porte pas sur l'IA, seul le Web est interrogé.
        class QueryRouterPdfOuWeb implements QueryRouter {

            private final PromptTemplate promptTemplate = PromptTemplate.from(
                    "Est-ce que la requête '{{requete}}' porte sur l'IA, le RAG, le fine-tuning "
                            + "ou les modèles de langage ? Réponds seulement par 'oui', 'non' ou 'peut-être'.");

            @Override
            public Collection<ContentRetriever> route(Query query) {
                Prompt prompt = promptTemplate.apply(Map.of("requete", query.text()));
                String reponse = model.chat(prompt.text()).trim().toLowerCase();
                System.out.println("== Le LLM pense que la requête porte sur l'IA : " + reponse);

                if (reponse.startsWith("non")) {
                    // La question n'a rien à voir avec le PDF : seulement le Web
                    return List.of(contentRetrieverWeb);
                }
                // "oui" ou "peut-être" : le PDF et le Web
                return List.of(contentRetrieverPdf, contentRetrieverWeb);
            }
        }

        QueryRouter queryRouter = new QueryRouterPdfOuWeb();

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