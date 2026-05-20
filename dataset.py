"""
dataset.py
----------
Built-in labelled text dataset for TextIQ.

Five categories with 30 samples each (150 total):
    Business    - economic news, markets, corporate events
    Sports      - match results, player news, tournaments
    Technology  - AI, gadgets, software, cybersecurity
    Politics    - government decisions, elections, law
    Health      - medicine, fitness, disease, research

This dataset is ready to use without any external downloads.
"""

DATA = [

    # ------------------------------------------------------------------ Business
    ("The stock market reached a record high after positive earnings from major tech companies this quarter.", "Business"),
    ("The central bank raised interest rates by half a percent to control rising inflation in the economy.", "Business"),
    ("The startup raised fifty million dollars in Series B funding to expand operations into new markets.", "Business"),
    ("Global oil prices fell sharply after OPEC announced plans to increase production output next month.", "Business"),
    ("The retail giant reported a twenty percent increase in online sales during the holiday shopping season.", "Business"),
    ("Trade negotiations between the two economies broke down over disagreements on agricultural tariff rates.", "Business"),
    ("The automobile company announced it would cut three thousand jobs as part of a cost-reduction strategy.", "Business"),
    ("Foreign direct investment in the country grew by thirty percent in the first half of the fiscal year.", "Business"),
    ("The real estate market slowed significantly as mortgage rates climbed to a fifteen-year high this month.", "Business"),
    ("The pharmaceutical company acquired its rival for twelve billion dollars in the largest deal of the year.", "Business"),
    ("Annual inflation dropped to four percent after months of aggressive monetary policy tightening by the bank.", "Business"),
    ("The logistics firm reported record revenue driven by the surge in e-commerce deliveries nationwide.", "Business"),
    ("The government announced tax incentives to encourage investment in renewable energy infrastructure projects.", "Business"),
    ("The banking sector posted strong profits despite concerns about rising non-performing loans in the economy.", "Business"),
    ("The manufacturing index fell for the third consecutive month signalling a slowdown in industrial output.", "Business"),
    ("The export sector grew by eighteen percent after a free trade agreement came into effect last quarter.", "Business"),
    ("Venture capital investment in fintech startups reached a record five billion dollars in the current year.", "Business"),
    ("The currency weakened against the dollar after the central bank cut rates unexpectedly in an emergency session.", "Business"),
    ("Consumer confidence rose to a two-year high as unemployment figures continued to improve month over month.", "Business"),
    ("The telecommunications company merged with its competitor creating the largest telecom group in the region.", "Business"),
    ("E-commerce platforms reported a forty percent jump in transactions during the annual online sale event.", "Business"),
    ("The finance minister presented the annual budget with increased spending on education and infrastructure.", "Business"),
    ("Commodity prices surged following supply chain disruptions caused by extreme weather in producing regions.", "Business"),
    ("The insurance sector introduced new digital products targeting young professionals seeking affordable cover.", "Business"),
    ("Corporate tax reform proposals sparked debate among business leaders and economists across the country.", "Business"),
    ("The airline reported its first annual profit in three years after recovering from pandemic-era losses.", "Business"),
    ("Investment in the domestic technology sector doubled as government offered subsidies to encourage growth.", "Business"),
    ("The property developer launched a new affordable housing project targeting middle-income urban families.", "Business"),
    ("Quarterly results from the banking group exceeded analyst expectations driven by strong lending activity.", "Business"),
    ("The startup ecosystem produced a record number of unicorns as investor appetite for tech remained strong.", "Business"),

    # ------------------------------------------------------------------ Sports
    ("The national cricket team won the series against England by four matches to one in a dominant campaign.", "Sports"),
    ("Manchester City secured the Premier League title with three games to spare after a convincing home win.", "Sports"),
    ("The tennis champion defeated her opponent in straight sets to claim her sixth grand slam title of her career.", "Sports"),
    ("The marathon runner set a new world record by finishing the race in under two hours and one minute.", "Sports"),
    ("The football manager was sacked after the club suffered ten consecutive defeats in all competitions.", "Sports"),
    ("Pakistan's fast bowler took six wickets in the innings earning the player of the match award easily.", "Sports"),
    ("The Olympic committee confirmed the host city for the next summer games after a close vote among members.", "Sports"),
    ("The basketball player signed a maximum contract extension keeping him with the franchise for five more years.", "Sports"),
    ("The boxing match was stopped in the seventh round when the referee ruled the challenger could not continue.", "Sports"),
    ("Youth football academies across the country are producing more talented players than ever before.", "Sports"),
    ("The cyclists completed the gruelling mountain stage in scorching heat with the leader extending his lead.", "Sports"),
    ("Squash players from Pakistan dominated the international championship winning gold and silver medals.", "Sports"),
    ("The football captain led his team to victory in the cup final with a goal in the dying minutes of play.", "Sports"),
    ("New doping regulations were introduced by the athletics federation to ensure fair competition at all levels.", "Sports"),
    ("The swimming team broke three national records at the championships held at the newly opened aquatic centre.", "Sports"),
    ("The rugby team trained for six weeks under extreme conditions to prepare for the southern hemisphere tour.", "Sports"),
    ("Sports injuries among professional players dropped significantly after clubs adopted advanced monitoring tools.", "Sports"),
    ("The golf tournament was postponed due to severe weather affecting the course and safety of competitors.", "Sports"),
    ("The kabaddi team qualified for the international championship by winning the regional qualifier tournament.", "Sports"),
    ("The national hockey team received new funding from the sports board to improve training and facilities.", "Sports"),
    ("The sprinter was disqualified from the final after a lane violation in the one hundred meters race.", "Sports"),
    ("The football league announced expansion plans adding two new franchises from major cities next season.", "Sports"),
    ("Volleyball gained huge popularity among youth after the national team's unexpected run in the world cup.", "Sports"),
    ("The young batsman scored his maiden test century becoming the youngest to do so in the team's history.", "Sports"),
    ("Fitness technology companies partnered with top sports clubs to monitor athlete performance and recovery.", "Sports"),
    ("The snooker player won his fourth world championship title in front of a packed Sheffield crowd.", "Sports"),
    ("A historic wrestling gold medal was won at the commonwealth games by the twenty-two-year-old athlete.", "Sports"),
    ("The Formula One team unveiled its new car with a radical aerodynamic design ahead of the new season.", "Sports"),
    ("Badminton fans celebrated as the national champion retained her title at the Asian games in dominant fashion.", "Sports"),
    ("The table tennis federation announced a national talent search program targeting players aged ten to fifteen.", "Sports"),

    # ------------------------------------------------------------------ Technology
    ("Artificial intelligence systems can now generate realistic videos from simple text descriptions in seconds.", "Technology"),
    ("The smartphone maker unveiled its latest flagship with a triple camera system and satellite connectivity.", "Technology"),
    ("Cybersecurity researchers discovered a critical vulnerability affecting millions of devices running old software.", "Technology"),
    ("The electric vehicle company achieved a range breakthrough with its new solid-state battery technology.", "Technology"),
    ("Quantum computing researchers maintained qubit coherence at room temperature for the first time in history.", "Technology"),
    ("The social media platform updated its algorithm to reduce misinformation spread by forty percent globally.", "Technology"),
    ("Software engineers released an open-source framework that simplifies building large-scale machine learning pipelines.", "Technology"),
    ("Cloud adoption in healthcare grew as hospitals moved patient records to secure encrypted remote servers.", "Technology"),
    ("The chip manufacturer announced plans to build a new semiconductor fabrication plant to ease global shortages.", "Technology"),
    ("Natural language processing models trained on massive text corpora can now summarise legal documents accurately.", "Technology"),
    ("A new satellite internet service provides broadband connectivity to remote villages with low latency performance.", "Technology"),
    ("Robotics automation in warehouses reduced order fulfilment time by sixty percent increasing efficiency greatly.", "Technology"),
    ("The operating system update introduced stronger privacy controls giving users more data management options.", "Technology"),
    ("Augmented reality tools are being adopted in surgical training to simulate complex operations safely.", "Technology"),
    ("The programming language became the most popular globally for data science due to its rich library ecosystem.", "Technology"),
    ("Blockchain technology is being used to secure supply chain records and verify product authenticity at scale.", "Technology"),
    ("The video conferencing platform added real-time translation supporting fifty languages for global remote teams.", "Technology"),
    ("Edge computing processes sensor data locally reducing latency in autonomous vehicle navigation systems.", "Technology"),
    ("The technology startup secured government contracts to deploy AI tools in public sector service delivery.", "Technology"),
    ("5G infrastructure rollout accelerated in metropolitan areas with operators reporting major speed improvements.", "Technology"),
    ("Generative AI tools helped designers produce creative content ten times faster than traditional workflows.", "Technology"),
    ("The search engine introduced an AI-powered answer feature that synthesises results from multiple trusted sources.", "Technology"),
    ("Wearable health devices now detect irregular heartbeats and blood oxygen drops alerting users instantly.", "Technology"),
    ("Autonomous delivery robots were deployed in three cities completing thousands of contactless deliveries daily.", "Technology"),
    ("The open-source community fixed a critical encryption bug within two hours of its public disclosure online.", "Technology"),
    ("Machine learning models trained on medical imaging data detected tumours with accuracy matching senior radiologists.", "Technology"),
    ("The digital payment platform processed over two trillion dollars in transactions during the financial year.", "Technology"),
    ("Computer vision systems installed at border crossings improved passenger processing speed by fifty percent.", "Technology"),
    ("The technology regulator proposed new rules requiring companies to disclose AI-generated content to users.", "Technology"),
    ("Federated learning allows hospitals to train diagnostic models without sharing sensitive patient data externally.", "Technology"),

    # ------------------------------------------------------------------ Politics
    ("The prime minister announced a comprehensive economic reform package designed to attract foreign investment.", "Politics"),
    ("Parliament passed the amended constitution after weeks of intense debate and cross-party negotiations.", "Politics"),
    ("The opposition leader called for early elections citing poor governance and rising cost of living concerns.", "Politics"),
    ("Diplomatic ties between the two nations improved significantly following a high-level bilateral summit.", "Politics"),
    ("Election results gave the ruling party a narrow majority requiring coalition negotiations with smaller groups.", "Politics"),
    ("The foreign minister completed a four-country tour to strengthen regional trade and diplomatic relationships.", "Politics"),
    ("New anti-corruption legislation was signed into law following years of advocacy by civil society groups.", "Politics"),
    ("International observers praised the election process as largely free and fair despite minor irregularities.", "Politics"),
    ("The president signed an executive order expanding healthcare access for low-income citizens across regions.", "Politics"),
    ("Protest marches drew large crowds in the capital as demonstrators demanded judicial reform and accountability.", "Politics"),
    ("The national assembly approved the budget after marathon sessions and last-minute amendments on spending.", "Politics"),
    ("The government launched a major privatisation programme to reduce public sector losses and raise revenue.", "Politics"),
    ("The court ruled the dissolution of the provincial assembly unconstitutional ordering fresh elections within ninety days.", "Politics"),
    ("Political analysts said youth voter turnout would be decisive in determining the outcome of the next election.", "Politics"),
    ("The senator delivered a lengthy address opposing proposed tax increases arguing they would harm middle-class families.", "Politics"),
    ("Bilateral agreements on defence energy and technology cooperation were signed during the state visit.", "Politics"),
    ("The ruling party convention elected a new party leader who pledged to rebuild unity before the general election.", "Politics"),
    ("The minister resigned following a leaked audio recording that sparked controversy over policy decisions made.", "Politics"),
    ("Parliamentary committees summoned senior officials to explain delays in delivering approved development projects.", "Politics"),
    ("The government extended emergency relief operations in flood-affected districts for an additional two months.", "Politics"),
    ("A new electoral law was passed standardising voting procedures and increasing transparency in campaign financing.", "Politics"),
    ("The chief minister held a press conference outlining steps taken to improve law and order in the province.", "Politics"),
    ("Talks between the government and opposition broke down over disagreements on the electoral commission's composition.", "Politics"),
    ("The ambassador presented credentials at the foreign ministry marking the restoration of full diplomatic relations.", "Politics"),
    ("Civil society groups submitted a petition demanding environmental protections be included in the new legislation.", "Politics"),
    ("Regional governors convened to coordinate disaster relief efforts and distribute aid more efficiently.", "Politics"),
    ("The human rights body published a report raising concerns about press freedoms and access to information.", "Politics"),
    ("The defence minister addressed parliament on the security situation along the northern border region.", "Politics"),
    ("New voter registration campaigns were launched to increase political participation among rural communities.", "Politics"),
    ("The newly formed coalition government announced its hundred-day plan covering economic and social priorities.", "Politics"),

    # ------------------------------------------------------------------ Health
    ("Researchers discovered a new protein that plays a key role in how cancer cells develop resistance to treatment.", "Health"),
    ("The ministry of health launched a nationwide polio vaccination drive targeting children under the age of five.", "Health"),
    ("A large clinical trial found the new drug reduced heart attack risk in high-risk patients by twenty-five percent.", "Health"),
    ("Mental health programmes in secondary schools significantly reduced stigma and encouraged help-seeking behaviour.", "Health"),
    ("Doctors recommend thirty minutes of moderate exercise daily to reduce the risk of type two diabetes onset.", "Health"),
    ("The hospital introduced robotic-assisted surgery improving precision and reducing patient recovery time significantly.", "Health"),
    ("Public health authorities warned about rising antibiotic resistance threatening the effectiveness of common treatments.", "Health"),
    ("A study linked prolonged exposure to urban air pollution with higher rates of childhood asthma and lung disease.", "Health"),
    ("The government expanded primary care centres in rural areas to improve healthcare access for underserved populations.", "Health"),
    ("A telemedicine platform connected urban doctors with rural patients removing the burden of long-distance travel.", "Health"),
    ("The dengue fever outbreak was contained after intensive fumigation campaigns and community awareness programmes.", "Health"),
    ("Genetic sequencing helped epidemiologists identify the origin of the outbreak tracing it to a specific food source.", "Health"),
    ("The pharmaceutical company received approval for an oral hepatitis treatment that cures the infection completely.", "Health"),
    ("New guidelines recommend adults over fifty undergo regular colorectal cancer screening for early detection.", "Health"),
    ("Sleep deprivation was linked to significantly higher cardiovascular disease risk in a ten-year longitudinal study.", "Health"),
    ("The blood bank issued an urgent appeal for donations after reserves dropped to critically low emergency levels.", "Health"),
    ("Maternal mortality declined in the province after investment in trained midwives and improved obstetric facilities.", "Health"),
    ("Obesity rates among teenagers rose sharply prompting calls for stricter regulations on junk food advertising.", "Health"),
    ("Organ donation registrations rose after a television campaign featured families who benefited from transplants.", "Health"),
    ("The flu vaccine was reformulated based on global viral surveillance data to better match the circulating strain.", "Health"),
    ("Exercise proved as effective as antidepressants for treating mild to moderate depression in a major clinical study.", "Health"),
    ("Researchers identified an Alzheimer's biomarker detectable in blood tests years before symptoms appear clinically.", "Health"),
    ("Mobile diagnostic vans screened thousands of residents for diabetes and hypertension in underserved urban areas.", "Health"),
    ("A peer support programme for new mothers reduced postpartum depression rates by thirty percent in pilot clinics.", "Health"),
    ("The smoking cessation service provided free nicotine replacement therapy helping over fifty thousand quit annually.", "Health"),
    ("Children with higher lead exposure showed measurable declines in learning and memory in long-term follow-up studies.", "Health"),
    ("The new medical college will increase the number of doctors trained in the province by forty percent each year.", "Health"),
    ("A rapid malaria test producing accurate results in fifteen minutes was distributed to health workers in rural areas.", "Health"),
    ("Palliative care expansion allowed more terminally ill patients to spend their final days comfortably at home.", "Health"),
    ("Water fluoridation at recommended levels reduced tooth decay in children without any associated safety concerns.", "Health"),
]


def get_data():
    texts  = [row[0] for row in DATA]
    labels = [row[1] for row in DATA]
    return texts, labels


def get_categories():
    return sorted(set(row[1] for row in DATA))


def get_stats():
    from collections import Counter
    labels = [row[1] for row in DATA]
    counts = Counter(labels)
    return {"total": len(DATA), "categories": sorted(counts.keys()), "per_class": dict(counts)}